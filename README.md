# Karaoke Pipeline

`make_karaoke.py` turns a music video and its lyrics into a karaoke video: the original vocals are replaced by an instrumental track, and word-by-word synced lyrics are burned into the picture.

## Features

- **Word-level lyric sync:** your `LYRICS.txt` is force-aligned to the isolated vocals (Demucs + stable-ts/Whisper). Each lyrics line becomes one subtitle line.
- **Three lines at a time:** when a line starts being sung, the previous one fades out and the next one fades into its place.
- **Countdown dots:** after a pause (default 4 s or more), the next line is preceded by `• • •` that turn orange one by one, right before the singing starts.
- **Orange sweep:** each word fills from white to orange as it is sung.
- **Automatic instrumental sync:** if your instrumental starts earlier or later than the video's audio, the offset is detected and corrected.
- **Silence trimming:** silence before and after the song is cut from the final video (a 0.3 s margin is kept).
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
pip install stable-ts demucs
```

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

- If no instrumental is provided, Demucs generates one.
- Keep each lyrics line reasonably short (about 48 characters); longer lines are squeezed horizontally to fit.

## Usage

```powershell
# English song, default model
python make_karaoke.py ./my_song

# French song, higher alignment accuracy
python make_karaoke.py ./my_song --lang fr --model medium
```

> **PowerShell tip:** if the folder name contains spaces, avoid a trailing backslash (`'.\My Song'`, not `'.\My Song\'`). The script tolerates it, but other tools may not.

### Options

| Option | Default | Description |
|---|---|---|
| `--lang` | `en` | Language code for alignment (`en`, `fr`, `es`, ...) |
| `--model` | `base` | Whisper model: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `--device` | `auto` | `auto` (GPU if available), `cuda` or `cpu` |
| `--pause` | `4.0` | Silence in seconds between lines that triggers a new page with the dot countdown |
| `--offset` | auto | Seconds the instrumental lags behind the video; negative if it starts early. Skips auto-detection |
| `--keep-silence` | off | Do not trim silence before and after the song |
| `--keep-temp` | off | Keep the temporary `_temp_karaoke` folder |

## How it works

1. Extract the audio from the video.
2. Separate vocals from music with Demucs (always, so alignment runs on clean vocals).
3. Detect how far the instrumental is offset from the video (if you supplied one).
4. Align `LYRICS.txt` to the vocals with stable-ts.
5. Write the `.ass` subtitle file (three-line display, countdown dots, orange sweep).
6. Burn the subtitles into a copy of the video, replacing the audio with the instrumental and trimming the silence.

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
- **Warning about instrumental sync:** the instrumental could not be matched to the video (different mix or edit). Set the shift manually with `--offset`.
- **`--device cuda` fails:** PyTorch cannot see the GPU; reinstall the CUDA build as described above.
