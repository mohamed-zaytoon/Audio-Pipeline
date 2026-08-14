from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

from .config import PipelineConfig
from .models import AudioItem
from .utils import ffmpeg_executable, require_executable, run_command, write_json


def download_playlist(cfg: PipelineConfig) -> list[AudioItem]:
    ffmpeg = ffmpeg_executable()
    _require_yt_dlp_module()
    output_root = cfg.output_dir
    output_root.mkdir(parents=True, exist_ok=True)

    subtitle_langs = ",".join(cfg.youtube.subtitle_languages)
    command = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--yes-playlist",
        "--ignore-errors",
        "-f",
        cfg.youtube.format_selector,
        "--extract-audio",
        "--audio-format",
        "wav",
        "--audio-quality",
        "0",
        "--ffmpeg-location",
        ffmpeg,
        "--write-info-json",
        "-o",
        str(output_root / "%(id)s" / "original" / "audio.%(ext)s"),
    ]
    if cfg.youtube.force_ipv4:
        command.append("--force-ipv4")
    if cfg.youtube.js_runtime:
        require_executable(cfg.youtube.js_runtime)
        command.extend(["--js-runtimes", cfg.youtube.js_runtime])
    if cfg.youtube.cookies_file:
        command.extend(["--cookies", cfg.youtube.cookies_file])
    if cfg.youtube.cookies_from_browser:
        command.extend(["--cookies-from-browser", cfg.youtube.cookies_from_browser])
    if cfg.download_limit:
        command.extend(["--playlist-end", str(cfg.download_limit)])
    if cfg.youtube.write_transcript:
        command.extend(["--write-auto-subs", "--write-subs", "--sub-langs", subtitle_langs, "--convert-subs", "vtt"])
    command.extend(cfg.youtube.extra_args)
    command.append(cfg.playlist_url)

    try:
        run_command(command)
    except RuntimeError as exc:
        items = discover_audio_items(output_root)
        if items:
            return items
        raise RuntimeError(
            "yt-dlp did not download any usable audio. Run this interpreter's pip upgrade command: "
            f"{sys.executable} -m pip install -U \"yt-dlp[default,curl-cffi]\". Keep "
            "youtube.js_runtime='node' and youtube.force_ipv4=true. If cookies are required, prefer "
            "youtube.cookies_file with an exported Netscape cookies.txt file; browser cookie extraction "
            "can fail on Windows with DPAPI errors."
        ) from exc
    return discover_audio_items(output_root)


def _require_yt_dlp_module() -> None:
    if importlib.util.find_spec("yt_dlp") is None:
        raise RuntimeError(
            "Python package yt-dlp is not installed in this interpreter. Run: "
            f"{sys.executable} -m pip install -U \"yt-dlp[default,curl-cffi]\""
        )


def discover_audio_items(output_root: Path) -> list[AudioItem]:
    items: list[AudioItem] = []
    for item_root in sorted(path for path in output_root.iterdir() if path.is_dir()):
        original_dir = item_root / "original"
        audio_path = original_dir / "audio.wav"
        if not audio_path.exists():
            candidates = sorted(original_dir.glob("audio.*"))
            wav_candidates = [path for path in candidates if path.suffix.lower() == ".wav"]
            if wav_candidates:
                audio_path = wav_candidates[0]
            else:
                continue

        metadata = _promote_metadata(item_root)
        _promote_transcripts(item_root)
        items.append(AudioItem(item_id=item_root.name, root=item_root, audio_path=audio_path, metadata_path=metadata))
    return items


def _promote_metadata(item_root: Path) -> Path:
    metadata_path = item_root / "metadata.json"
    if metadata_path.exists():
        return metadata_path
    matches = sorted((item_root / "original").glob("*.info.json"))
    if matches:
        shutil.copyfile(matches[0], metadata_path)
    return metadata_path


def _promote_transcripts(item_root: Path) -> None:
    transcript_dir = item_root / "transcript"
    transcript_dir.mkdir(parents=True, exist_ok=True)
    for subtitle in (item_root / "original").glob("*.vtt"):
        target = transcript_dir / "youtube_subtitles.vtt"
        if not target.exists():
            shutil.copyfile(subtitle, target)
            write_json(transcript_dir / "transcript.json", {"cues": _parse_vtt_cues(target)})


def _parse_vtt_cues(path: Path) -> list[dict[str, object]]:
    cues: list[dict[str, object]] = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        if "-->" not in line:
            index += 1
            continue
        left, right = line.split("-->", 1)
        start = _parse_vtt_timestamp(left.strip())
        end = _parse_vtt_timestamp(right.strip().split()[0])
        index += 1
        text_lines: list[str] = []
        while index < len(lines) and lines[index].strip():
            text_lines.append(lines[index].strip())
            index += 1
        if start is not None and end is not None:
            cues.append({"start": start, "end": end, "text": " ".join(text_lines)})
    return cues


def _parse_vtt_timestamp(value: str) -> float | None:
    try:
        parts = value.replace(",", ".").split(":")
        if len(parts) == 3:
            hours = int(parts[0])
            minutes = int(parts[1])
            seconds = float(parts[2])
        elif len(parts) == 2:
            hours = 0
            minutes = int(parts[0])
            seconds = float(parts[1])
        else:
            return None
        return hours * 3600 + minutes * 60 + seconds
    except ValueError:
        return None
