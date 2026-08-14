from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


_ffmpeg_executable: str | None = None


def configure_ffmpeg(path: str | None) -> str:
    global _ffmpeg_executable
    requested = path or os.environ.get("AUDIO_PIPELINE_FFMPEG")
    if requested:
        _ffmpeg_executable = require_executable(requested)
        return _ffmpeg_executable
    resolved = shutil.which("ffmpeg")
    if resolved:
        _ffmpeg_executable = resolved
        return _ffmpeg_executable
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        _ffmpeg_executable = get_ffmpeg_exe()
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "FFmpeg was not found. Install project dependencies, set ffmpeg_path in config.json, "
            "or set AUDIO_PIPELINE_FFMPEG in .env."
        ) from exc
    return _ffmpeg_executable


def ffmpeg_executable() -> str:
    global _ffmpeg_executable
    if _ffmpeg_executable is None:
        _ffmpeg_executable = configure_ffmpeg(None)
    return _ffmpeg_executable


def require_executable(name: str) -> str:
    candidate = Path(name).expanduser()
    resolved = str(candidate.resolve()) if candidate.is_file() else shutil.which(name)
    if not resolved:
        raise RuntimeError(
            f"Required executable '{name}' was not found. Add it to PATH, set ffmpeg_path in "
            "config.json, or set AUDIO_PIPELINE_FFMPEG in .env."
        )
    return resolved


def run_command(command: list[str], cwd: Path | None = None) -> None:
    try:
        subprocess.run(command, cwd=cwd, check=True)
    except FileNotFoundError as exc:
        raise RuntimeError(f"Executable not found while running: {command[0]}") from exc
    except subprocess.CalledProcessError as exc:
        joined = " ".join(command)
        raise RuntimeError(f"Command failed with exit code {exc.returncode}: {joined}") from exc


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def format_timestamp(seconds: float) -> str:
    millis = int(round(max(0.0, seconds) * 1000))
    whole, ms = divmod(millis, 1000)
    return f"{whole:06d}.{ms:03d}"


def chunk_filename(start: float, end: float) -> str:
    return f"{format_timestamp(start)}-{format_timestamp(end)}.wav"


def ffmpeg_normalize(input_path: Path, output_path: Path, sample_rate: int) -> None:
    ffmpeg = ffmpeg_executable()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            ffmpeg,
            "-y",
            "-i",
            str(input_path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-vn",
            str(output_path),
        ]
    )


def ffmpeg_extract(input_path: Path, output_path: Path, start: float, end: float) -> None:
    ffmpeg = ffmpeg_executable()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.0, end - start)
    run_command(
        [
            ffmpeg,
            "-y",
            "-ss",
            f"{start:.3f}",
            "-i",
            str(input_path),
            "-t",
            f"{duration:.3f}",
            "-acodec",
            "pcm_s16le",
            str(output_path),
        ]
    )


def ffmpeg_silence_like(reference: Path, output_path: Path) -> None:
    ffmpeg = ffmpeg_executable()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_command(
        [
            ffmpeg,
            "-y",
            "-i",
            str(reference),
            "-af",
            "volume=0",
            str(output_path),
        ]
    )
