from __future__ import annotations

import shutil
import shlex
import sys
import tempfile
from pathlib import Path

from .config import PipelineConfig
from .models import AudioItem
from .utils import ffmpeg_silence_like, run_command, write_json


def separate_audio(item: AudioItem, cfg: PipelineConfig) -> dict[str, object]:
    separated = item.root / "separated"
    dialogue_dir = separated / "dialogue"
    music_dir = separated / "music"
    sfx_dir = separated / "sound_effects"
    for path in (dialogue_dir, music_dir, sfx_dir):
        path.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "item_id": item.item_id,
        "separation_backend": cfg.separation.backend,
        "dialogue_quality": "unknown",
        "music_quality": "unknown",
        "sound_effects_quality": "unknown",
    }

    if cfg.separation.backend in {"demucs", "hybrid"}:
        _run_demucs(item.audio_path, dialogue_dir / "dialogue_raw.wav", music_dir / "music.wav", cfg)
        manifest["dialogue_quality"] = "demucs_vocals"
        manifest["music_quality"] = "demucs_no_vocals"
    elif cfg.separation.backend == "audiosep":
        _run_audiosep_or_raise(item.audio_path, dialogue_dir / "dialogue_raw.wav", "Arabic dialogue and conversation", cfg)
        _run_audiosep_or_raise(item.audio_path, music_dir / "music.wav", "music", cfg)
        manifest["dialogue_quality"] = "audiosep"
        manifest["music_quality"] = "audiosep"

    sfx_path = sfx_dir / "sound_effects.wav"
    if cfg.separation.backend in {"audiosep", "hybrid"} and cfg.separation.audiosep_enabled:
        try:
            _run_audiosep_or_raise(item.audio_path, sfx_path, cfg.separation.sfx_query, cfg)
            manifest["sound_effects_quality"] = "audiosep"
        except RuntimeError as exc:
            ffmpeg_silence_like(item.audio_path, sfx_path)
            manifest["sound_effects_quality"] = "fallback_silence"
            manifest["sound_effects_note"] = str(exc)
    else:
        ffmpeg_silence_like(item.audio_path, sfx_path)
        manifest["sound_effects_quality"] = "fallback_silence"

    write_json(item.root / "manifest.json", manifest)
    return manifest


def _run_demucs(input_path: Path, dialogue_path: Path, music_path: Path, cfg: PipelineConfig) -> None:
    with tempfile.TemporaryDirectory(prefix="audio-pipeline-demucs-") as tmp:
        out_dir = Path(tmp)
        run_command(
            [
                sys.executable,
                "-m",
                "demucs.separate",
                "-n",
                cfg.separation.demucs_model,
                "--two-stems",
                "vocals",
                "-o",
                str(out_dir),
                str(input_path),
            ]
        )
        stem_dir = out_dir / cfg.separation.demucs_model / input_path.stem
        vocals = stem_dir / "vocals.wav"
        no_vocals = stem_dir / "no_vocals.wav"
        if not vocals.exists() or not no_vocals.exists():
            raise RuntimeError(f"Demucs did not produce expected stems under {stem_dir}")
        shutil.copyfile(vocals, dialogue_path)
        shutil.copyfile(no_vocals, music_path)


def _run_audiosep_or_raise(input_path: Path, output_path: Path, query: str, cfg: PipelineConfig) -> None:
    if not cfg.separation.audiosep_command:
        raise RuntimeError("AudioSep is enabled but separation.audiosep_command is not configured")
    command = cfg.separation.audiosep_command.format(
        input=str(input_path),
        output=str(output_path),
        query=query,
        device=cfg.device,
    )
    run_command(shlex.split(command))
    if not output_path.exists():
        raise RuntimeError("AudioSep command finished but did not create the expected output file")
