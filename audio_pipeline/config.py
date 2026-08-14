from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SeparationConfig:
    backend: str = "hybrid"
    demucs_model: str = "htdemucs"
    audiosep_enabled: bool = False
    audiosep_command: str | None = None
    sfx_query: str = "sound effects, non-speech, non-music sounds"


@dataclass(frozen=True)
class DiarizationConfig:
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    model: str = "pyannote/speaker-diarization-3.1"


@dataclass(frozen=True)
class VadConfig:
    threshold: float = 0.5
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 300
    speech_padding_ms: int = 120


@dataclass(frozen=True)
class ChunkingConfig:
    min_chunk_seconds: float = 0.5
    max_chunk_seconds: float = 30.0
    merge_gap_seconds: float = 0.7


@dataclass(frozen=True)
class YoutubeConfig:
    write_transcript: bool = True
    subtitle_languages: list[str] = field(default_factory=lambda: ["ar", "ar.*"])
    js_runtime: str | None = "node"
    cookies_from_browser: str | None = None
    cookies_file: str | None = None
    format_selector: str = "bestaudio[ext=m4a]/bestaudio/best"
    force_ipv4: bool = True
    extra_args: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class PipelineConfig:
    playlist_url: str
    output_dir: Path = Path("output")
    download_limit: int | None = None
    process_limit: int | None = None
    audio_format: str = "wav"
    sample_rate: int = 16000
    hf_token_env: str = "HF_TOKEN"
    device: str = "auto"
    ffmpeg_path: str | None = None
    separation: SeparationConfig = field(default_factory=SeparationConfig)
    diarization: DiarizationConfig = field(default_factory=DiarizationConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    youtube: YoutubeConfig = field(default_factory=YoutubeConfig)


def load_config(path: str | Path) -> PipelineConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    cfg = _config_from_dict(raw)
    validate_config(cfg)
    return cfg


def _config_from_dict(raw: dict[str, Any]) -> PipelineConfig:
    if not raw.get("playlist_url"):
        raise ValueError("config.json must include a non-empty playlist_url")

    return PipelineConfig(
        playlist_url=str(raw["playlist_url"]),
        output_dir=Path(raw.get("output_dir", "output")),
        download_limit=raw.get("download_limit"),
        process_limit=raw.get("process_limit"),
        audio_format=str(raw.get("audio_format", "wav")),
        sample_rate=int(raw.get("sample_rate", 16000)),
        hf_token_env=str(raw.get("hf_token_env", "HF_TOKEN")),
        device=str(raw.get("device", "auto")),
        ffmpeg_path=raw.get("ffmpeg_path") or os.environ.get("AUDIO_PIPELINE_FFMPEG"),
        separation=SeparationConfig(**raw.get("separation", {})),
        diarization=DiarizationConfig(**raw.get("diarization", {})),
        vad=VadConfig(**raw.get("vad", {})),
        chunking=ChunkingConfig(**raw.get("chunking", {})),
        youtube=YoutubeConfig(**raw.get("youtube", {})),
    )


def validate_config(cfg: PipelineConfig) -> None:
    if cfg.audio_format != "wav":
        raise ValueError("Only audio_format='wav' is supported for normalized pipeline output")
    if cfg.device not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    if cfg.separation.backend not in {"demucs", "audiosep", "hybrid"}:
        raise ValueError("separation.backend must be one of: demucs, audiosep, hybrid")
    for name in ("download_limit", "process_limit"):
        value = getattr(cfg, name)
        if value is not None and int(value) < 1:
            raise ValueError(f"{name} must be null or >= 1")
    if cfg.sample_rate < 8000:
        raise ValueError("sample_rate must be >= 8000")
    if not 0.0 < cfg.vad.threshold < 1.0:
        raise ValueError("vad.threshold must be between 0 and 1")
    if cfg.chunking.min_chunk_seconds <= 0:
        raise ValueError("chunking.min_chunk_seconds must be > 0")
    if cfg.chunking.max_chunk_seconds < cfg.chunking.min_chunk_seconds:
        raise ValueError("chunking.max_chunk_seconds must be >= min_chunk_seconds")
    if not isinstance(cfg.youtube.extra_args, list):
        raise ValueError("youtube.extra_args must be a list of yt-dlp command arguments")
