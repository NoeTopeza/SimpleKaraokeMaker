import argparse
import os
import re
import shutil
import subprocess
import sys
import traceback
import warnings
from collections import deque
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import stable_whisper
import torch
from tqdm import tqdm

VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".wma", ".aiff"}

FADE = 0.3             # seconds for a line to fade in or out
HOLD = 1.0             # seconds the last line before a pause stays after being sung
LEAD_IN = 1.0          # seconds a new page is visible before its countdown starts
DOT_STEP = 0.6         # seconds between each countdown dot turning orange
SLOT_Y = (820, 910, 1000)  # bottom of each of the 3 on-screen line slots (PlayResY 1080)
MAX_LINE_CHARS = 48    # longer lines get squeezed horizontally so they never wrap into another slot
DOT = "\u2022"
TRIM_MARGIN = 0.3      # seconds of silence kept before and after the song when trimming

MODEL_DIR = Path(__file__).resolve().parent / "models"
# Karaoke (lead vs backing vocals) models available through audio-separator
SEP_MODELS = {
    "viperx": "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
    "becruily": "bs_roformer_karaoke_frazer_becruily.ckpt",
    "anvuew": "bs_roformer_karaoke_anvuew.ckpt",
    "gabox": "mel_band_roformer_karaoke_gabox_v2.ckpt",
}

# Default sung colours per singer as RRGGBB (unsung text stays white)
SINGER_PALETTE = ["FFA500", "00BFFF", "FF4FD8", "7CFC00", "FFE000", "FF5050"]
DEFAULT_SINGER = "A"


LOG_FILE = Path(__file__).resolve().parent / "make_karaoke_logs.log"
BAR_RE = re.compile(r"\d+%\|")
BAR_PARTS_RE = re.compile(r"(\d+)%\|[^|]*\|\s*(.*)")
BAR_WIDTH = 30
BAR_FILL = "\u2588"
LABEL_WIDTH = 20
BAR_COLS = 70
VERBOSE = False
_log_handle = None


class KaraokeError(Exception):
    """A problem with one song folder (missing files...) that should not stop the other folders."""


def log(msg: str = "", console: bool = False):
    """Append a line to the log file; also print it when `console` is set or in verbose mode."""
    global _log_handle
    if _log_handle is None:
        _log_handle = LOG_FILE.open("a", encoding="utf-8", buffering=1)
    for line in str(msg).splitlines() or [""]:
        _log_handle.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {line}\n")
    if console or VERBOSE:
        print(msg, flush=True)


def log_warning(message, category, filename, lineno, file=None, line=None):
    log(f"[PYWARN] {category.__name__}: {message}")


def console_width() -> int:
    return shutil.get_terminal_size((100, 24)).columns - 1


def render_bar(label: str, text: str) -> str:
    """Redraw a child process's tqdm line as a bar that fits on one console row.

    The line must never wrap, or each carriage-return update stacks a new copy on screen.
    """
    match = BAR_PARTS_RE.search(text)
    pct, stats = int(match[1]), re.sub(r"(\d+\.\d{2})\d+", r"\1", match[2])
    fill = BAR_FILL if (sys.stdout.encoding or "").lower().startswith("utf") else "#"
    done = round(BAR_WIDTH * pct / 100)
    line = f"{label:<{LABEL_WIDTH}}: {pct:3d}%|{fill * done}{' ' * (BAR_WIDTH - done)}| {stats}"
    width = console_width()
    return line[:width].ljust(width)


def run_cmd(cmd, cwd=None, env=None, label=None, duration=None):
    """Run a command and raise an error if it fails.

    All output goes to the log file. The console only shows the command's progress bars,
    prefixed with `label`, unless --verbose is on. For FFmpeg, pass `duration` (seconds of
    output) to get a progress bar.
    """
    if duration:
        cmd = [cmd[0], "-progress", "pipe:1", "-nostats", *cmd[1:]]
    log(f"[CMD] {' '.join(map(str, cmd))}")
    env = dict(env or os.environ, TQDM_NCOLS=str(BAR_COLS))
    bar = None
    if duration:
        bar = tqdm(total=round(float(duration), 1), unit="s", ncols=min(LABEL_WIDTH + BAR_COLS, console_width()), desc=f"{label:<{LABEL_WIDTH}}",
                   bar_format="{desc}: {percentage:3.0f}%|{bar}| {n:.0f}/{total:.0f}s [{elapsed}<{remaining}]")

    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = deque(maxlen=25)
    pending, bar_open, last_bar = b"", False, None
    try:
        while chunk := proc.stdout.read1(65536):
            pending += chunk
            *parts, pending = re.split(rb"[\r\n]", pending)
            for raw in parts:
                text = raw.decode("utf-8", "replace").rstrip()
                if not text:
                    continue
                if bar is not None and text.startswith("out_time_us="):
                    value = text.partition("=")[2]
                    if value.isdigit():
                        bar.n = min(int(value) / 1e6, bar.total)
                        bar.refresh()
                    continue
                if duration and re.match(r"^[\w.]+=", text):
                    continue  # other FFmpeg -progress keys
                if BAR_RE.search(text):
                    last_bar = text
                    if VERBOSE or label:
                        sys.stdout.write("\r" + render_bar(label or "", text))
                        sys.stdout.flush()
                        bar_open = True
                    continue
                tail.append(text)
                if VERBOSE and bar_open:
                    print()
                    bar_open = False
                log(text)
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if bar_open:
        print()
    if last_bar:
        log(last_bar)
    if bar is not None:
        if proc.returncode == 0:
            bar.n = bar.total
        bar.close()
    if proc.returncode != 0:
        if not VERBOSE:
            print("\n".join(tail))
        raise RuntimeError(f"Command failed with exit code {proc.returncode}")


def separate_lead_backing(vocals: Path, out_dir: Path, model: str, device: str):
    """Split a vocals stem into (lead, backing) with a karaoke model run by audio-separator.

    The model returns the lead vocal as "Vocals" and everything else in its input
    (here: the backing vocals) as "Instrumental".
    """
    out_dir.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    env = dict(os.environ)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    run_cmd([
        sys.executable, "-c", "from audio_separator.utils.cli import main; main()",
        str(vocals), "-m", model, "--model_file_dir", str(MODEL_DIR),
        "--output_dir", str(out_dir), "--output_format", "WAV",
    ], env=env, label="Lead/backing split")
    lead = next(iter(sorted(out_dir.glob("*(Vocals)*.wav"))), None)
    backing = next(iter(sorted(out_dir.glob("*(Instrumental)*.wav"))), None)
    if not lead or not backing:
        found = ", ".join(p.name for p in out_dir.iterdir())
        raise RuntimeError(f"Model {model} did not produce Vocals/Instrumental stems (found: {found})")
    return lead, backing


def mix_audio(first: Path, second: Path, output: Path, second_gain_db: float = 0.0):
    """Sum two audio files (no normalisation, with a limiter against clipping)."""
    run_cmd([
        "ffmpeg", "-y", "-i", str(first), "-i", str(second),
        "-filter_complex",
        f"[1:a]volume={second_gain_db}dB[b];[0:a][b]amix=inputs=2:normalize=0:duration=longest,alimiter=limit=0.97",
        str(output),
    ], label="Mixing audio", duration=media_duration(first))


TAG_RE = re.compile(r"^\s*\[\s*([^\]\[+]+?(?:\s*\+\s*[^\]\[+]+?)*)\s*\]\s*(.*)$")


def parse_lyrics(text: str):
    """Split LYRICS.txt into its non-empty lines, each with its text, singers and overlap flag.

    A line may start with a tag such as [A], [B] or [A+B]. Untagged lines keep the previous
    line's singers (default A). A leading `&` (before or after the tag) marks a line sung at
    the same time as the line before it.
    """
    lines = []
    current = (DEFAULT_SINGER,)
    for raw in text.splitlines():
        overlap = False
        if raw.lstrip().startswith("&"):
            overlap, raw = True, raw.lstrip()[1:]
        m = TAG_RE.match(raw)
        if m:
            current = tuple(sorted({s.strip() for s in m.group(1).split("+") if s.strip()}))
            raw = m.group(2)
        if raw.lstrip().startswith("&"):
            overlap, raw = True, raw.lstrip()[1:]
        if raw.strip():
            lines.append(SimpleNamespace(text=raw.strip(), singers=current, overlap=overlap and bool(lines)))
    return lines


def parse_color(value: str):
    value = value.strip().lstrip("#")
    if len(value) != 6:
        raise ValueError(f"Invalid colour '{value}', expected RRGGBB")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def build_singer_colors(singer_sets, overrides: str):
    """Return {singer: (r, g, b)} using the palette in alphabetical order, then user overrides."""
    names = sorted({s for group in singer_sets for s in group})
    colors = {n: parse_color(SINGER_PALETTE[i % len(SINGER_PALETTE)]) for i, n in enumerate(names)}
    for item in filter(None, (overrides or "").split(",")):
        name, _, value = item.partition("=")
        colors[name.strip()] = parse_color(value)
    return colors


def ass_color(rgb) -> str:
    r, g, b = rgb
    return f"&H00{b:02X}{g:02X}{r:02X}"


def find_inputs(folder: Path):
    """Locate lyrics, optional instrumental and video in the target folder, whatever they are named.

    Lyrics: LYRICS.txt, else a .txt with "lyric" in its name, else any .txt.
    Instrumental: a file with "instrumental" (or "no_vocals") in its name, else an audio-only file.
    Video: the remaining video file, taken by elimination.
    """
    files = [
        f for f in sorted(folder.iterdir())
        if f.is_file() and "_karaoke" not in f.name.lower() and "instrumental_generated" not in f.name.lower()
    ]

    def pick(candidates, what):
        if len(candidates) > 1:
            log(f"[WARN] Several {what} candidates ({', '.join(c.name for c in candidates)}); "
                f"using {candidates[0].name}. Rename the others or move them out of the folder.", console=True)
        return candidates[0] if candidates else None

    # Lyrics
    texts = [f for f in files if f.suffix.lower() == ".txt"]
    lyrics = pick(
        [f for f in texts if f.name.lower() == "lyrics.txt"]
        or [f for f in texts if "lyric" in f.name.lower()]
        or texts,
        "lyrics",
    )

    # Instrumental: named as such (audio files first), otherwise any audio-only file
    media = [f for f in files if f.suffix.lower() in VIDEO_EXTS | AUDIO_EXTS]
    named = [f for f in media if "instrumental" in f.name.lower() or "no_vocals" in f.name.lower()]
    instrumental = pick(
        [f for f in named if f.suffix.lower() in AUDIO_EXTS] or named
        or [f for f in media if f.suffix.lower() in AUDIO_EXTS],
        "instrumental",
    )

    # Video: what is left
    video = pick([f for f in media if f.suffix.lower() in VIDEO_EXTS and f != instrumental], "video")

    if not video:
        raise KaraokeError(f"No video file found in {folder} (besides the instrumental)")
    if not lyrics:
        raise KaraokeError(f"No lyrics text file (.txt) found in {folder}")

    return video, lyrics, instrumental


def load_mono(path: Path, sr: int = 8000) -> np.ndarray:
    """Decode any audio/video file to a mono float32 signal at `sr` Hz."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True, check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def video_size(path: Path):
    """Display width and height of the first video stream (sample aspect ratio applied)."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,sample_aspect_ratio", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    width, height, *sar = proc.stdout.strip().split(",")
    num, _, den = (sar[0] if sar else "").partition(":")
    ratio = int(num) / int(den) if num.isdigit() and den.isdigit() and int(num) and int(den) else 1.0
    return round(int(width) * ratio), int(height)


def widescreen_filter(width: int, height: int) -> str:
    """FFmpeg filter padding a frame of the given display size to 16:9 with black bars ('' if already 16:9)."""
    if abs(width / height - 16 / 9) < 0.01:
        return ""
    out_h = max(height, -(-width * 9 // 16))
    out_h += out_h % 2
    out_w = round(out_h * 16 / 9)
    out_w += out_w % 2
    return f"scale={width}:{height},setsar=1,pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:black"


def add_title(ass_file: Path, title: str, end: float):
    """Add a title shown at the top of the screen for the whole song to an .ass file."""
    text = ass_file.read_text(encoding="utf-8")
    style = ("Style: Title,Arial,84,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,"
             "-1,0,0,0,100,100,0,0,1,4,2,8,100,100,90,1\n")
    title = title.replace("{", "(").replace("}", ")")
    event = f"Dialogue: 1,0:00:00.00,{format_ass_time(end)},Title,,0,0,0,,{{\\q0\\fad(500,0)}}{title}\n"
    text = text.replace("\n[Events]", f"{style}\n[Events]", 1) + event
    ass_file.write_text(text, encoding="utf-8")


def media_duration(path: Path) -> float:
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(proc.stdout.strip())


def audible_range(path: Path, threshold_db: float = -50.0, window: float = 0.05, sr: int = 8000):
    """Return (start, end) in seconds of the part of the file louder than `threshold_db` dBFS."""
    samples = load_mono(path, sr)
    block = int(sr * window)
    frames = samples[: len(samples) // block * block].reshape(-1, block)
    loud = np.flatnonzero(np.sqrt((frames ** 2).mean(axis=1)) > 10 ** (threshold_db / 20))
    if not len(loud):
        return 0.0, len(samples) / sr
    return loud[0] * window, (loud[-1] + 1) * window


def onset_envelope(path: Path, sr: int = 8000, rate: int = 1000) -> np.ndarray:
    """Decode audio to mono and return its positive amplitude changes sampled at `rate` Hz."""
    samples = load_mono(path, sr)
    block = sr // rate
    env = np.abs(samples[: len(samples) // block * block]).reshape(-1, block).mean(axis=1)
    onset = np.maximum(np.diff(env), 0.0)
    return onset - onset.mean()


def find_audio_offset(reference: Path, other: Path, max_shift: float = 30.0, rate: int = 1000):
    """Return (seconds `other` lags behind `reference`, confidence z-score) via cross-correlation."""
    a = onset_envelope(reference, rate=rate)
    b = onset_envelope(other, rate=rate)
    nfft = 1 << (len(a) + len(b) - 1).bit_length()
    corr = np.fft.irfft(np.conj(np.fft.rfft(a, nfft)) * np.fft.rfft(b, nfft), nfft)
    max_lag = int(max_shift * rate)
    lags = np.concatenate([np.arange(0, max_lag + 1), np.arange(-max_lag, 0)])
    values = np.concatenate([corr[: max_lag + 1], corr[-max_lag:]])
    best = int(np.argmax(values))
    confidence = (values[best] - values.mean()) / (values.std() + 1e-12)
    return lags[best] / rate, confidence


def format_ass_time(seconds: float) -> str:
    """Convert seconds to ASS timestamp format (H:MM:SS.cc)."""
    total_cs = int(round(max(0.0, seconds) * 100))
    hrs, rem = divmod(total_cs, 360000)
    mins, rem = divmod(rem, 6000)
    secs, cs = divmod(rem, 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def karaoke_text(seg, line_start: float, countdown: bool) -> str:
    """Build the \\k-tagged text of one line, timed relative to when the line appears."""
    cursor = round(line_start * 100)

    def until(t: float) -> int:
        nonlocal cursor
        dur = max(0, round(t * 100) - cursor)
        cursor += dur
        return dur

    parts = []
    if countdown:
        # Three dots turn orange one by one (\k switches instantly), the last one a step before the line starts
        step = min(DOT_STEP, (seg.start - line_start) / 3)
        wait = until(seg.start - 3 * step)
        if wait:
            parts.append(f"{{\\k{wait}}}")
        for n in range(3):
            parts.append(f"{{\\k{until(seg.start - (2 - n) * step)}}}{DOT} ")

    for i, w in enumerate(seg.words):
        gap = until(w.start)
        if gap:
            parts.append(f"{{\\k{gap}}}")
        dur = max(1, round(w.end * 100) - cursor)
        cursor += dur
        word_text = w.word.replace("\n", " ")
        if i == 0:
            word_text = word_text.lstrip()
        parts.append(f"{{\\kf{dur}}}{word_text}")

    return "".join(parts).rstrip()


def collapsed_segments(segments, min_mean_word=0.06, crushed_word=0.03):
    """Indexes of segments whose words got squeezed into (almost) no time, i.e. failed alignments.

    A line counts as failed when its words average under `min_mean_word` seconds, or when at
    least half of them (lines of 3+ words) last `crushed_word` seconds or less: a couple of
    normal words can otherwise hide a line that is mostly crushed.
    """
    bad = []
    for i, s in enumerate(segments):
        if not s.words:
            continue
        durations = np.array([w.end - w.start for w in s.words])
        if durations.mean() < min_mean_word or (
                len(durations) >= 3 and (durations <= crushed_word).mean() >= 0.5):
            bad.append(i)
    return bad


def align_lines(model, texts, audio, lang: str, retry_audio=None):
    """Align lyrics lines (one segment each) on `audio`, a path or a 16 kHz signal.

    Lines that come out squeezed are aligned again on `retry_audio` and replaced when the retry
    does better.
    """
    text = "\n".join(texts)
    segments = list(model.align(audio, text, language=lang, original_split=True).segments)
    bad = collapsed_segments(segments)
    if bad and retry_audio is not None:
        log(f"[INFO] {len(bad)}/{len(segments)} lines aligned poorly; retrying those on all vocals...")
        alt = list(model.align(retry_audio, text, language=lang, original_split=True).segments)
        if len(alt) == len(segments):
            alt_bad = set(collapsed_segments(alt))
            segments = [alt[i] if i in bad and i not in alt_bad else s for i, s in enumerate(segments)]
    return segments


def align_lyrics(model, lines, lang: str, main_audio: Path, retry_audio, overlap_audio: Path):
    """Align parsed lyrics lines and return (segment, singers) pairs sorted by start time.

    Regular lines are aligned in one pass on `main_audio`. Lines marked as overlapping are
    aligned separately on `overlap_audio` (the backing vocals), within the stretch of audio
    around the line they overlap, so two lines can be sung at the same time.
    """
    main = [line for line in lines if not line.overlap]
    segments = align_lines(model, [line.text for line in main], str(main_audio), lang,
                           str(retry_audio) if retry_audio else None)
    if len(segments) != len(main):
        log(f"[WARN] {len(main)} lyrics lines but {len(segments)} aligned lines; singer colours disabled",
            console=True)
        pairs = [(s, (DEFAULT_SINGER,)) for s in segments]
    else:
        pairs = list(zip(segments, (line.singers for line in main)))

    groups = {}  # index of the overlapped main line -> overlapping lines
    anchor = -1
    for line in lines:
        if line.overlap:
            groups.setdefault(anchor, []).append(line)
        else:
            anchor += 1
    if groups and len(segments) == len(main):
        log(f"[INFO] Aligning {sum(map(len, groups.values()))} overlapping lines on {overlap_audio.name}...")
        rate = 16000
        wave = load_mono(overlap_audio, rate)
        retry_wave = load_mono(retry_audio, rate) if retry_audio and retry_audio != overlap_audio else None
        for a, group in groups.items():
            nxt = segments[a + 1] if a + 1 < len(segments) else None
            t0 = max(0.0, segments[a].start - 1.0)
            t1 = max(segments[a].end + 5.0, nxt.end if nxt else 0.0) + 1.0
            clip = slice(int(t0 * rate), int(t1 * rate))
            found = align_lines(model, [line.text for line in group], wave[clip], lang,
                                retry_wave[clip] if retry_wave is not None else None)
            for seg in found:
                seg.offset_time(t0)
            if len(found) != len(group):
                log(f"[WARN] Overlapping lines after '{main[a].text}' could not be matched one to one",
                    console=True)
            pairs += zip(found, (line.singers for line in group))
    return sorted(pairs, key=lambda p: p[0].start)


def style_name(group) -> str:
    return "Karaoke_" + "_".join(re.sub(r"\W", "", s) or "x" for s in group)


def generate_ass(result, output_ass: Path, pause: float, line_singers=None, colors=None):
    """Write a karaoke .ass file showing 3 lines at a time, with a dot countdown after each pause.

    Lines are grouped into pages separated by pauses of at least `pause` seconds: a line sung
    after such a pause is not shown in advance; it appears shortly before, with the countdown.
    Each page fills the 3 slots top to bottom; when a line starts being sung, the previous one
    fades out and the line 3 positions later fades into its slot.

    `line_singers` holds one tuple of singer names per segment of `result`; each distinct
    group gets its own style whose sung colour is the singer's colour (duets: the average).
    """
    all_segments = list(result.segments)
    if line_singers is None or len(line_singers) != len(all_segments):
        if line_singers is not None:
            log(f"[WARN] {len(line_singers)} tagged lyrics lines but {len(all_segments)} aligned lines; "
                "singer colours disabled", console=True)
        line_singers = [(DEFAULT_SINGER,)] * len(all_segments)
    colors = colors or build_singer_colors(line_singers, "")

    def sung_rgb(group):
        rgbs = [colors.get(s, parse_color(SINGER_PALETTE[0])) for s in group]
        return tuple(round(sum(c[i] for c in rgbs) / len(rgbs)) for i in range(3))

    groups = sorted(set(line_singers))
    # Colors in ASS are &HAABBGGRR (BGR hex)
    # PrimaryColour = singer colour -> sung text
    # SecondaryColour = White (&H00FFFFFF) -> unsung text
    style_lines = "".join(
        f"Style: {style_name(g)},Arial,68,{ass_color(sung_rgb(g))},&H00FFFFFF,&H00000000,&H80000000,"
        "-1,0,0,0,100,100,0,0,1,4,2,2,40,40,80,1\n"
        for g in groups
    )
    header = """[Script Info]
Title: Generated Karaoke
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
""" + style_lines + """
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]

    singers_of = {id(s): g for s, g in zip(all_segments, line_singers)}
    segs = [s for s in all_segments if s.words]
    pages = []
    sung_until = None  # overlapping lines can end after the line that follows them
    for seg in segs:
        if sung_until is None or seg.start - sung_until >= pause:
            pages.append([])
        pages[-1].append(seg)
        sung_until = max(sung_until or 0.0, seg.end)

    fade_ms = int(FADE * 1000)
    prev_clear = 0.0
    for p, page in enumerate(pages):
        show = max(prev_clear, page[0].start - 3 * DOT_STEP - LEAD_IN)
        # Shorten the last line's hold before a short pause so the next countdown keeps its full pace
        next_start = pages[p + 1][0].start if p + 1 < len(pages) else float("inf")
        hold = min(HOLD, max(0.0, next_start - max(s.end for s in page) - 2 * FADE - 3 * DOT_STEP))
        vanish = [
            max(page[k + 1].start, seg.end) if k + 1 < len(page) else seg.end + hold
            for k, seg in enumerate(page)
        ]
        for k, seg in enumerate(page):
            # A slot is reused only once its previous line has fully faded out
            appear = show if k < 3 else vanish[k - 3] + FADE
            countdown = k == 0
            text = karaoke_text(seg, appear, countdown)

            visible_len = len("".join(w.word for w in seg.words).strip()) + (6 if countdown else 0)
            squeeze = f"\\fscx{100 * MAX_LINE_CHARS // visible_len}" if visible_len > MAX_LINE_CHARS else ""
            tags = f"{{\\an2\\pos(960,{SLOT_Y[k % 3]})\\fad({fade_ms},{fade_ms}){squeeze}}}"

            lines.append(
                f"Dialogue: 0,{format_ass_time(appear)},{format_ass_time(vanish[k] + FADE)},"
                f"{style_name(singers_of[id(seg)])},,0,0,0,,{tags}{text}\n"
            )
        prev_clear = max(vanish) + FADE

    output_ass.write_text("".join(lines), encoding="utf-8")
    log(f"[OK] Saved subtitles to: {output_ass}")


def main():
    parser = argparse.ArgumentParser(description="Generate karaoke .ass and burn into video.")
    parser.add_argument("folders", type=Path, nargs="+", metavar="folder",
                        help="One or more song folders (video, lyrics, optional instrumental), processed in order")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Show all details in the console (they are always written to make_karaoke_logs.log)")
    parser.add_argument("--lang", default="en", help="Language code for alignment (e.g., en, fr, es)")
    parser.add_argument("--model", default="base", help="Whisper model size (tiny, base, small, medium, large-v3)")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary extracted audio files")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                        help="Device for Demucs and Whisper (auto = GPU if available)")
    parser.add_argument("--pause", type=float, default=2.5,
                        help="Gap (seconds) after a line from which the next line is not shown in advance "
                             "but waits and starts with the dot countdown")
    parser.add_argument("--offset", type=float, default=None,
                        help="Seconds the instrumental lags behind the video (default: auto-detect); "
                             "negative if it starts early")
    parser.add_argument("--keep-silence", action="store_true",
                        help="Do not trim the silence before and after the song in the final video")
    parser.add_argument("--sep-model", default="viperx",
                        help="Karaoke lead/backing model: viperx, becruily, anvuew, gabox, a model filename "
                             "supported by audio-separator, or 'none' to skip lead/backing separation")
    parser.add_argument("--align-on", choices=["auto", "lead", "vocals"], default="auto",
                        help="Align lyrics on the lead vocal, on all vocals, or auto (lead first, then retry "
                             "badly aligned lines on all vocals)")
    parser.add_argument("--backing", action="store_true",
                        help="Mix the extracted backing vocals over a supplied instrumental "
                             "(only if that instrumental has no backing vocals)")
    parser.add_argument("--backing-gain", type=float, default=-6.0,
                        help="Level in dB of the backing vocals mixed over the instrumental")
    parser.add_argument("--black-background", action="store_true",
                        help="Replace the video picture with a black background showing the song title at the top")
    parser.add_argument("--singer-colors", default="",
                        help="Override singer colours, e.g. 'A=FFA500,B=00BFFF' (RRGGBB)")
    args = parser.parse_args()

    global VERBOSE
    VERBOSE = args.verbose
    warnings.showwarning = log_warning
    log(f"===== {' '.join(sys.argv)}")

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif args.device == "cuda" and not torch.cuda.is_available():
        log("Error: --device cuda requested but PyTorch cannot see a CUDA GPU", console=True)
        sys.exit(1)
    else:
        device = args.device
    log(f"[INFO] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    failed = []
    for n, raw in enumerate(args.folders, 1):
        # PowerShell turns a quoted path ending in '\' (e.g. '.\My Song\') into 'My Song"'
        folder = Path(str(raw).strip().strip('"\'')).resolve()
        if len(args.folders) > 1:
            log(f"\n=== [{n}/{len(args.folders)}] {folder.name}", console=True)
        try:
            if not folder.is_dir():
                raise KaraokeError(f"Folder not found: {folder}")
            process_folder(folder, args, device)
        except Exception as e:
            log(f"Error: {e}", console=True)
            log(traceback.format_exc())
            failed.append(folder.name)
    if failed:
        if len(args.folders) > 1:
            log(f"\n{len(failed)}/{len(args.folders)} folder(s) failed: {', '.join(failed)} "
                f"(details in {LOG_FILE.name})", console=True)
        sys.exit(1)


_whisper_models = {}


def get_whisper_model(name: str, device: str):
    if (name, device) not in _whisper_models:
        _whisper_models[(name, device)] = stable_whisper.load_model(name, device=device)
    return _whisper_models[(name, device)]


def process_folder(folder: Path, args, device: str):
    """Build the karaoke .ass and video for one song folder."""
    video, lyrics_file, instrumental = find_inputs(folder)
    log(f"Video:        {video.name}", console=True)
    log(f"Lyrics:       {lyrics_file.name}", console=True)
    log(f"Instrumental: {instrumental.name if instrumental else 'none found (generated from the video)'}",
        console=True)

    temp_dir = folder / "_temp_karaoke"
    temp_dir.mkdir(exist_ok=True)
    extracted_audio = temp_dir / "full_audio.wav"

    try:
        # 1. Extract original audio from video
        video_duration = media_duration(video)
        run_cmd([
            "ffmpeg", "-y", "-i", str(video),
            "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
            str(extracted_audio)
        ], label="Extracting audio", duration=video_duration)

        # 2. Isolate vocals with Demucs; alignment must run on vocals only, not the full mix
        log("[INFO] Running Demucs to isolate vocals for alignment...")
        run_cmd([
            sys.executable, "-m", "demucs",
            "--two-stems=vocals",
            "-d", device,
            "-o", str(temp_dir),
            str(extracted_audio)
        ], label="Vocal separation")
        stem_dir = temp_dir / "htdemucs" / "full_audio"
        vocals_audio = stem_dir / "vocals.wav"
        no_vocals_audio = stem_dir / "no_vocals.wav"

        # 2b. Split the vocals into lead and backing so choruses and harmonies are not mistaken for the lead
        lead_audio, backing_audio = vocals_audio, None
        sep_model = None if args.sep_model.lower() == "none" else SEP_MODELS.get(args.sep_model.lower(), args.sep_model)
        if sep_model:
            log(f"[INFO] Separating lead and backing vocals with {sep_model}...")
            lead_audio, backing_audio = separate_lead_backing(vocals_audio, temp_dir / "karaoke", sep_model, device)
        if args.backing and not backing_audio:
            log("[WARN] --backing needs a karaoke model (--sep-model); ignoring it", console=True)
        align_audio = vocals_audio if args.align_on == "vocals" else lead_audio

        offset = 0.0
        use_backing = False
        generated_instrumental = not instrumental
        if not instrumental:
            instrumental = folder / "instrumental_generated.wav"
            if backing_audio:
                mix_audio(no_vocals_audio, backing_audio, instrumental)  # keep the choruses in the backing track
            else:
                shutil.copy(no_vocals_audio, instrumental)
            log(f"[OK] Generated instrumental: {instrumental.name}")
        elif args.offset is not None:
            offset = args.offset
            log(f"[INFO] Using instrumental offset from --offset: {offset:+.3f}s")
        else:
            # The Demucs no_vocals stem is in sync with the video, so it is the reference for the instrumental
            offset, confidence = find_audio_offset(stem_dir / "no_vocals.wav", instrumental)
            if confidence < 8:
                log(f"[WARN] Could not reliably sync the instrumental (best guess {offset:+.3f}s, "
                    f"confidence {confidence:.1f}); using it unshifted. Use --offset to set it manually.",
                    console=True)
                offset = 0.0
            else:
                log(f"[INFO] Instrumental offset vs video: {offset:+.3f}s (confidence {confidence:.1f})")
        if args.backing and backing_audio and not generated_instrumental:
            use_backing = True
            log(f"[INFO] Mixing backing vocals over the instrumental at {args.backing_gain:+.1f} dB")

        # 3. Force-align LYRICS.txt to the lead vocal with stable-ts, one subtitle line per lyrics line
        log(f"[INFO] Aligning lyrics using Whisper ({args.model}, lang={args.lang}, on {args.align_on})...")
        lyrics_lines = parse_lyrics(lyrics_file.read_text(encoding="utf-8"))
        line_singers = [line.singers for line in lyrics_lines]
        singer_colors = build_singer_colors(line_singers, args.singer_colors)
        if len(set(line_singers)) > 1:
            log("[INFO] Singers: " + ", ".join(f"{s} (#{'%02X%02X%02X' % c})" for s, c in singer_colors.items()))
        model = get_whisper_model(args.model, device)
        # Karaoke models sometimes file a stacked chorus under "backing", leaving the lead stem empty there
        retry_audio = vocals_audio if args.align_on == "auto" and align_audio != vocals_audio else None
        pairs = align_lyrics(model, lyrics_lines, args.lang, align_audio, retry_audio,
                             backing_audio or vocals_audio)
        segments = [seg for seg, _ in pairs]
        for i in collapsed_segments(segments):
            words = " ".join(w.word.strip() for w in segments[i].words)
            log(f"[WARN] Line could not be aligned reliably (check LYRICS.txt or the audio): {words}", console=True)

        # 4. Generate .ass file
        ass_file = folder / f"{video.stem}_karaoke.ass"
        generate_ass(SimpleNamespace(segments=segments), ass_file, args.pause,
                     [singers for _, singers in pairs], singer_colors)

        # 5. Burn subtitles into a new copy of the video, replacing its audio with the instrumental
        output_video = folder / f"{video.stem}_karaoke.mp4"
        # Cut points on the video timeline: where the (shifted) instrumental is audible, plus a small margin
        cut_start, cut_end = 0.0, video_duration
        if not args.keep_silence:
            audible_start, audible_end = audible_range(instrumental)
            cut_start = max(cut_start, audible_start - offset - TRIM_MARGIN)
            cut_end = min(cut_end, audible_end - offset + TRIM_MARGIN)
            log(f"[INFO] Trimming silence: keeping {cut_start:.2f}s to {cut_end:.2f}s of the video")

        # Video is trimmed after the ass filter so subtitles keep the original video timing
        # (a safely named copy avoids FFmpeg filter escaping problems with ' , [ ] : in the video's file name)
        shutil.copy(ass_file, temp_dir / "subs.ass")
        video_filter = f"ass={temp_dir.name}/subs.ass"
        if args.black_background:
            video_input = ["-f", "lavfi", "-i", "color=c=black:s=1920x1080:r=30"]
            add_title(temp_dir / "subs.ass", re.sub(r"_karaoke$", "", video.stem, flags=re.I), video_duration)
        else:
            video_input = ["-i", video.name]
            # Subtitles are laid out for a 16:9 frame; other shapes get black bars instead of stretched text
            pad = widescreen_filter(*video_size(video))
            if pad:
                log("[INFO] Video is not 16:9; adding black bars ({}x{})".format(*pad.split("pad=")[1].split(":")[:2]))
                video_filter = f"{pad},{video_filter}"
        if cut_start > 0:
            video_filter += f",trim=start={cut_start:.3f},setpts=PTS-STARTPTS"
        audio_start = offset + cut_start
        backing_input, audio_map = [], "1:a:0"
        if audio_start > 0:
            instrumental_input = ["-ss", f"{audio_start:.3f}", "-i", instrumental.name]
            instrumental_chain = "anull"
        else:
            instrumental_input = ["-i", instrumental.name]
            instrumental_chain = f"adelay={round(-audio_start * 1000)}:all=1" if audio_start < 0 else "anull"
        audio_filter = [] if instrumental_chain == "anull" else ["-af", instrumental_chain]
        if use_backing:
            # The backing stem is on the video timeline (no offset); the instrumental is shifted to match it
            backing_input = (["-ss", f"{cut_start:.3f}"] if cut_start > 0 else []) + ["-i", str(backing_audio)]
            audio_filter = ["-filter_complex",
                            f"[1:a]{instrumental_chain}[inst];[2:a]volume={args.backing_gain}dB[bk];"
                            "[inst][bk]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.97[aout]"]
            audio_map = "[aout]"
        log(f"[INFO] Burning subtitles into {output_video.name}...")
        encoders = [["-c:v", "libx264", "-crf", "18", "-preset", "fast"]]
        if device == "cuda":
            encoders.insert(0, ["-c:v", "h264_nvenc", "-rc", "vbr", "-cq", "19", "-preset", "p5"])
        for i, encoder in enumerate(encoders):
            try:
                # Running with cwd=folder avoids Windows path-escaping issues in FFmpeg's ass filter
                run_cmd([
                    "ffmpeg", "-y",
                    *video_input,
                    *instrumental_input,
                    *backing_input,
                    "-map", "0:v:0",
                    "-map", audio_map,
                    "-vf", video_filter,
                    *audio_filter,
                    *encoder,
                    "-c:a", "aac", "-b:a", "192k",
                    "-t", f"{cut_end - cut_start:.3f}",
                    output_video.name
                ], cwd=folder, label="Burning video", duration=cut_end - cut_start)
                log(f"Done: {output_video}", console=True)
                break
            except RuntimeError as e:
                if i < len(encoders) - 1:
                    log(f"[WARN] {encoder[1]} encoding failed ({e}), retrying with {encoders[i + 1][1]}...",
                        console=True)
                else:
                    raise KaraokeError(f"Video burning failed ({e}), but your .ass file is ready at: {ass_file}")
    finally:
        if not args.keep_temp and temp_dir.exists():
            shutil.rmtree(temp_dir)


if __name__ == "__main__":
    main()
