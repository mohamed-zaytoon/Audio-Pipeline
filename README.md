# Arabic Audio Chunking Extraction Pipeline

This project downloads audio from a YouTube playlist, separates dialogue/music/sound effects, removes silence from dialogue, diarizes speakers, and writes timestamped Arabic conversation chunks.

## Setup

Install Python 3.10-3.12. The Python dependencies include a bundled FFmpeg fallback;
you can instead set `ffmpeg_path` in JSON or `AUDIO_PIPELINE_FFMPEG` in `.env`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[separation,diarization,vad,dev]"
```

For pyannote diarization, accept the model terms on Hugging Face and put your token in `.env`:

```powershell
copy .env.example .env
notepad .env
```

## Usage

Copy `config.example.json` to `config.json`, edit the playlist URL and limits, then run:

```powershell
python -m audio_pipeline run --config config.json
```

If YouTube returns HTTP 403, update yt-dlp and its impersonation support with the same
Python interpreter used to run the pipeline:

```powershell
python -m pip install -U "yt-dlp[default,curl-cffi]"
```

Keep `youtube.js_runtime` set to `node`, `youtube.force_ipv4` set to `true`, and
prefer the default `bestaudio[ext=m4a]/bestaudio/best` format selector. If cookies
are required, export a Netscape `cookies.txt` file and set `youtube.cookies_file`;
browser cookie extraction can fail on Windows with DPAPI errors.

Individual stages:

```powershell
python -m audio_pipeline download --config config.json
python -m audio_pipeline process --config config.json
```

## Output

Each downloaded audio receives its own directory:

```text
output/
  VIDEO_ID/
    metadata.json
    transcript/
    original/audio.wav
    separated/dialogue/dialogue_raw.wav
    separated/dialogue/dialogue_clean.wav
    separated/music/music.wav
    separated/sound_effects/sound_effects.wav
    chunking_dir/speakers_02/000012.350-000018.920.wav
    segments.json
    manifest.json
```

`hybrid` separation uses Demucs for vocals/music and optionally an external AudioSep command for sound effects. If AudioSep is disabled or unavailable, `sound_effects.wav` is a silent placeholder and `manifest.json` marks it as fallback quality.
