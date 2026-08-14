from __future__ import annotations

import os
from pathlib import Path

from .config import PipelineConfig
from .models import Segment


def diarize(dialogue_path: Path, cfg: PipelineConfig) -> list[Segment]:
    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise RuntimeError("Install pyannote.audio to run speaker diarization: pip install pyannote.audio") from exc

    token = os.environ.get(cfg.hf_token_env)
    if not token:
        raise RuntimeError(f"Set {cfg.hf_token_env} with a Hugging Face token before running diarization")

    pipeline = Pipeline.from_pretrained(cfg.diarization.model, use_auth_token=token)
    device = _resolve_device(cfg.device)
    if device:
        import torch

        pipeline.to(torch.device(device))

    kwargs: dict[str, int] = {}
    if cfg.diarization.num_speakers is not None:
        kwargs["num_speakers"] = cfg.diarization.num_speakers
    if cfg.diarization.min_speakers is not None:
        kwargs["min_speakers"] = cfg.diarization.min_speakers
    if cfg.diarization.max_speakers is not None:
        kwargs["max_speakers"] = cfg.diarization.max_speakers

    diarization = pipeline(str(dialogue_path), **kwargs)
    segments: list[Segment] = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        segments.append(Segment(start=float(turn.start), end=float(turn.end), speaker=str(speaker)))
    return sorted(segments, key=lambda item: (item.start, item.end))


def _resolve_device(device: str) -> str | None:
    if device == "cpu":
        return "cpu"
    if device == "cuda":
        return "cuda"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return None
