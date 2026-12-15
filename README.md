# Karaoke Pipeline

`make_karaoke.py` turns a music video and its lyrics into a karaoke video: the original vocals are replaced by an instrumental track, and word-by-word synced lyrics are burned into the picture.

## Features

- **Word-level lyric sync:** your `LYRICS.txt` is force-aligned to the **lead vocal** only (Demucs, then a karaoke lead/backing model, then stable-ts/Whisper). Backing vocals and choruses no longer confuse the alignment. Each lyrics line becomes one subtitle line.
- **Multiple singers:** tag lyrics lines with `[A]`, `[B]`, `[A+B]`; each singer gets their own colour and duets get a blended colour.
- **Backing vocals preserved:** a generated instrumental keeps the choruses; with your own instrumental you can mix the extracted backing vocals back in (`--backing`).
- **Three lines at a time:** when a line starts being sung, the previous one fades out and the next one fades into its place.
- **Countdown dots:** after a pause (default 2.5 s or more), the next line is not shown in advance. It appears shortly before it is sung, preceded by `• • •` that turn orange one by one.
- **Colour sweep:** each word fills from white to the singer's colour (orange by default) as it is sung.
- **Automatic instrumental sync:** if your instrumental starts earlier or later than the video's audio, the offset is detected and corrected.
- **Silence trimming:** silence before and after the song is cut from the final video (a 0.3 s margin is kept).
- **Any video shape:** square or portrait videos get black bars to fill a 16:9 frame, so the lyrics are never stretched. Or drop the picture entirely with `--black-background` (black screen with the song title).
- **GPU support:** Demucs, Whisper and the final video encode use an NVIDIA GPU when available.

## Requirements

- Python 3.10+
- FFmpeg (`ffmpeg -version` and `ffprobe -version` must work in your terminal)
- Optional: an NVIDIA GPU for much faster processing

## Installation

```powershell
# 1. Create and activate a virtual environment
python -m venv karaoke_venv

# Windows (PowerShell)
.\karaoke_venv\Scripts\Activate.ps1
# macOS / Linux
# source karaoke_venv/bin/activate

# 2. Install dependencies
pip install --upgrade pip
pip install stable-ts demucs "audio-separator[gpu]" audioread
```

On first use, the karaoke model (about 0.9 GB) is downloaded into the `models/` folder next to the script.

> If you install the CUDA build of PyTorch (below) **after** this step, or reinstall `audio-separator`, pin your torch version so pip does not swap it for the CPU build, e.g. with a constraints file containing `torch==2.11.0+cu128` and `torchaudio==2.11.0+cu128`, and pass `-c constraints.txt`.

### GPU acceleration (NVIDIA)

Install the CUDA build of PyTorch, replacing any CPU-only build:

```powershell
pip uninstall -y torch torchaudio
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Check that it works:

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Notes on GPU memory: `base`, `small` and `medium` Whisper models fit in 6 GB; `large-v3` needs about 10 GB.

## Folder structure

Put your files in one folder:

```text
my_song/
├── video.mp4            # any .mp4, .mkv, .mov or .webm
├── LYRICS.txt           # plain text, one subtitle line per line
└── instrumental.mp3     # optional: .wav, .mp3, .flac or .m4a, name containing "instrumental"
```

- **File names do not have to match.** The script finds the files itself:
  - *Lyrics:* `LYRICS.txt`, otherwise a `.txt` with "lyric" in its name, otherwise any `.txt`.
  - *Instrumental:* a file with "instrumental" (or "no_vocals") in its name (audio or video), otherwise an audio-only file (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`, `.opus`, `.aac`, `.wma`, `.aiff`).
  - *Video:* the remaining video file (`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`, `.m4v`), found by elimination.
  - If several files match a role, the first by name is used and a warning lists the others. Output files from earlier runs (`*_karaoke*`, `instrumental_generated*`) are ignored.
- If no instrumental is provided, one is generated (music plus the backing vocals) as `instrumental_generated.wav`.
- Keep each lyrics line reasonably short (about 48 characters); longer lines are squeezed horizontally to fit.

## Usage

```powershell
# English song, default model
python make_karaoke.py ./my_song

# French song, higher alignment accuracy
python make_karaoke.py ./my_song --lang fr --model medium

# Several songs in a row, with the same options
python make_karaoke.py ./Projects/A ./Projects/B ./Projects/C --lang en
```

By default the console only shows the files picked for each song, the progress bars and the result. Everything else (commands, model output, alignment details, warnings) is appended to `make_karaoke_logs.log` next to the script; add `-v` to also see it in the console. When several folders are given, a failing folder is reported and skipped, and the others still run.

> **PowerShell tip:** if the folder name contains spaces, avoid a trailing backslash (`'.\My Song'`, not `'.\My Song\'`). The script tolerates it, but other tools may not.

### Options

| Option | Default | Description |
|---|---|---|
| `--lang` | `en` | Language code for alignment (`en`, `fr`, `es`, ...) |
| `--model` | `base` | Whisper model: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--device` | `auto` | `auto` (GPU if available), `cuda` or `cpu` |
| `--pause` | `2.5` | Gap in seconds after a line beyond which the next line waits and gets the dot countdown |
| `-v`, `--verbose` | off | Show full details in the console (always written to `make_karaoke_logs.log`) |
| `--offset` | auto | Seconds the instrumental lags behind the video; negative if it starts early. Skips auto-detection |
| `--keep-silence` | off | Do not trim silence before and after the song |
| `--keep-temp` | off | Keep the temporary `_temp_karaoke` folder |
| `--sep-model` | `viperx` | Lead/backing karaoke model: `viperx`, `becruily`, `anvuew`, `gabox`, any filename supported by audio-separator, or `none` to skip |
| `--align-on` | `auto` | `auto`: align on the lead vocal, then retry badly aligned lines (typically stacked choruses and backing lines) on all vocals. Or force `lead` or `vocals` |
| `--backing` | off | Mix the extracted backing vocals over a supplied instrumental |
| `--backing-gain` | `-6` | Level in dB of the backing vocals mixed in |
| `--black-background` | off | Replace the video picture with a black 1920×1080 background showing the song title (the video file name) at the top |
| `--singer-colors` | palette | Override singer colours, e.g. `A=FFA500,B=00BFFF` (RRGGBB) |

## Multiple singers

Start a line of `LYRICS.txt` with a tag. Untagged lines keep the previous line's tag (default `A`):

```text
[A] She'll never know what's eating me alive
A hungry demigod that will not be denied
[B] I am foundering on the absence of desire meant for me
[A+B] On a wing of innocence, fly me outta here
```

### Singers overlapping

When a line is sung at the same time as the line before it (an echo or a counter-melody over the main line), start it with `&`, before or after the tag:

```text
[A] I hope you've had fun, we're just about done.
[B]& (I know we've had fun: you're just about done.)
```

The `&` lines are aligned separately on the backing vocals extracted by the karaoke model, within the stretch of song around the line they overlap, and the two lines light up on screen at the same time. Lines that alternate (one singer answers after the other has finished) need no `&`.

This works when the overlapping voice is mixed as a backing voice, which is the usual case and what the karaoke models separate. Use `--model medium` for such songs: the default `base` model often misplaces words when two voices sing together. Keep each lyrics line on one line of the file; a sentence split over two lines becomes two subtitle lines.

### Colours

- Sung text sweeps from white to the singer's colour. Default palette: `A` orange, `B` blue, `C` pink, `D` green, `E` yellow, `F` red.
- A duet line (`[A+B]`) uses the average of its singers' colours.
- Tags are removed before alignment. Singers are per line, not per word.

## Choosing a karaoke model

| `--sep-model` | Notes |
|---|---|
| `viperx` (default) | Mel-Band RoFormer by aufr33 and viperx, SDR 10.20. About 0.9 GB, fits in 6 GB of GPU memory, the most consistent choice |
| `becruily` | BS-RoFormer by frazer and becruily. About 0.2 GB. Often better at telling lead from backing in harmonies and duets |
| `anvuew` | BS-RoFormer by anvuew, SDR about 10.2. Can leak lead vocals into the backing stem |
| `gabox` | Mel-Band RoFormer v2 by Gabox |

Try `becruily` first if a song's lead is mixed up with its harmonies. Higher-scoring models exist on the MVSEP website but cannot be run locally.

## Backing vocals and your own instrumental

- **No instrumental supplied:** the generated instrumental is the music plus the extracted backing vocals, so choruses are kept.
- **Instrumental supplied:** it is used as is, for the best instrument quality. Add `--backing` to mix the extracted backing vocals under it (default -6 dB). The extracted backing is lower quality than your clean instrumental, so keep it quiet, and only use `--backing` when your instrumental has no backing vocals, otherwise they will be doubled.

## How it works

1. Extract the audio from the video.
2. Separate vocals from music with Demucs.
3. Split the vocals into lead and backing with a karaoke model.
4. Detect how far the instrumental is offset from the video (if you supplied one).
5. Align `LYRICS.txt` to the lead vocal with stable-ts.
6. Write the `.ass` subtitle file (three-line display, countdown dots, per-singer colours).
7. Burn the subtitles into a copy of the video, replacing the audio with the instrumental (plus optional backing vocals) and trimming the silence.

## Outputs

Created inside the song folder:

| File | Description |
|---|---|
| `video_karaoke.ass` | Synced subtitles, timed to the original untrimmed video. Open it with that video in Aegisub to tweak word timings. |
| `video_karaoke.mp4` | Final video: instrumental audio, burned-in karaoke subtitles, silence trimmed |
| `instrumental_generated.wav` | Only if you did not provide an instrumental |

## Tuning the look

Constants at the top of `make_karaoke.py`:

| Constant | Purpose |
|---|---|
| `FADE` | Fade in/out duration of a line |
| `HOLD` | How long the last line before a pause stays on screen |
| `DOT_STEP` | Seconds between countdown dots |
| `TRIM_MARGIN` | Silence kept at each end when trimming |

## Troubleshooting

- **Words flash by or lag in one section:** the alignment struggled there. Try a larger model (`--model medium`) and check that `LYRICS.txt` matches what is actually sung (repeated verses must be written out in full).
- **`Line could not be aligned reliably` warning:** that lyrics line stayed squeezed after the automatic retry. Check that the line is really sung in the song and spelled as sung, or try a larger `--model`.
- **A song failed:** the console shows the error and the last lines of the failing command; the full traceback is in `make_karaoke_logs.log`.
- **Messages about `cublasLt64_13.dll` / onnxruntime CUDA 13 (in the log or with `-v`):** harmless. The karaoke models run through PyTorch, which does use your GPU.
- **Warning about instrumental sync:** the instrumental could not be matched to the video (different mix or edit). Set the shift manually with `--offset`.
- **`--device cuda` fails:** PyTorch cannot see the GPU; reinstall the CUDA build as described above.
