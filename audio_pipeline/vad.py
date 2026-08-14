from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from .config import PipelineConfig
from .models import Segment


def detect_speech(dialogue_path: Path, clean_path: Path, cfg: PipelineConfig) -> list[Segment]:
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError("Install silero-vad to run dialogue cleanup: pip install silero-vad") from exc

    model = load_silero_vad()
    # Avoid torchaudio's torchcodec backend on Windows. soundfile reads PCM WAV
    # reliably without requiring torchcodec's native FFmpeg DLLs.
    import torch

    samples, source_rate = sf.read(str(dialogue_path), dtype="float32", always_2d=True)
    if source_rate != cfg.sample_rate:
        raise RuntimeError(
            f"VAD input sample rate is {source_rate} Hz; expected {cfg.sample_rate} Hz. "
            "The dialogue file must be normalized before VAD."
        )
    wav = torch.from_numpy(np.asarray(samples).T).mean(dim=0)
    timestamps = get_speech_timestamps(
        wav,
        model,
        sampling_rate=cfg.sample_rate,
        threshold=cfg.vad.threshold,
        min_speech_duration_ms=cfg.vad.min_speech_duration_ms,
        min_silence_duration_ms=cfg.vad.min_silence_duration_ms,
        speech_pad_ms=cfg.vad.speech_padding_ms,
    )
    segments = [
        Segment(start=entry["start"] / cfg.sample_rate, end=entry["end"] / cfg.sample_rate)
        for entry in timestamps
        if entry["end"] > entry["start"]
    ]

    if segments:
        sf.write(
            str(clean_path),
            _collect_speech(wav, timestamps).detach().cpu().numpy(),
            cfg.sample_rate,
            subtype="PCM_16",
        )
    else:
        shutil.copyfile(dialogue_path, clean_path)
    return segments


def _collect_speech(wav, timestamps):
    import torch

    chunks = [wav[item["start"] : item["end"]] for item in timestamps if item["end"] > item["start"]]
    if not chunks:
        return wav
    return torch.cat(chunks)
