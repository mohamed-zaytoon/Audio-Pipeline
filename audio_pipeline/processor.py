from __future__ import annotations

from pathlib import Path

from .config import PipelineConfig
from .diarization import diarize
from .downloader import discover_audio_items
from .models import AudioItem, Segment
from .segments import count_speakers, filter_short_segments, intersect_segments, merge_segments, split_long_segments
from .separation import separate_audio
from .utils import chunk_filename, ffmpeg_extract, ffmpeg_normalize, write_json
from .vad import detect_speech


def process_downloads(cfg: PipelineConfig) -> list[Path]:
    items = discover_audio_items(cfg.output_dir)
    if cfg.process_limit:
        items = items[: cfg.process_limit]
    outputs: list[Path] = []
    for item in items:
        outputs.append(process_item(item, cfg))
    return outputs


def process_item(item: AudioItem, cfg: PipelineConfig) -> Path:
    normalized = item.root / "original" / "audio.wav"
    if item.audio_path != normalized or cfg.sample_rate != 44100:
        temp_normalized = item.root / "original" / "audio.normalized.wav"
        ffmpeg_normalize(item.audio_path, temp_normalized, cfg.sample_rate)
        temp_normalized.replace(normalized)
        item = AudioItem(item_id=item.item_id, root=item.root, audio_path=normalized, metadata_path=item.metadata_path)

    separate_audio(item, cfg)

    dialogue_raw = item.root / "separated" / "dialogue" / "dialogue_raw.wav"
    dialogue_analysis = item.root / "separated" / "dialogue" / "dialogue_analysis.wav"
    ffmpeg_normalize(dialogue_raw, dialogue_analysis, cfg.sample_rate)
    dialogue_clean = item.root / "separated" / "dialogue" / "dialogue_clean.wav"
    speech_segments = detect_speech(dialogue_analysis, dialogue_clean, cfg)
    diarized_segments = diarize(dialogue_analysis, cfg)
    chunks = build_chunks(speech_segments, diarized_segments, cfg)
    speaker_count = count_speakers(chunks)
    chunk_root = item.root / "chunking_dir" / f"speakers_{speaker_count:02d}"
    chunk_root.mkdir(parents=True, exist_ok=True)

    chunk_records = []
    for segment in chunks:
        output_path = chunk_root / chunk_filename(segment.start, segment.end)
        ffmpeg_extract(item.audio_path, output_path, segment.start, segment.end)
        chunk_records.append({**segment.to_dict(), "path": str(output_path.relative_to(item.root))})

    write_json(
        item.root / "segments.json",
        {
            "item_id": item.item_id,
            "speaker_count": speaker_count,
            "speech_segments": [segment.to_dict() for segment in speech_segments],
            "diarization_segments": [segment.to_dict() for segment in diarized_segments],
            "chunks": chunk_records,
        },
    )
    return item.root


def build_chunks(speech_segments: list[Segment], diarized_segments: list[Segment], cfg: PipelineConfig) -> list[Segment]:
    if diarized_segments:
        chunks = intersect_segments(speech_segments, diarized_segments)
    else:
        chunks = speech_segments
    chunks = merge_segments(chunks, cfg.chunking.merge_gap_seconds)
    chunks = split_long_segments(chunks, cfg.chunking.max_chunk_seconds)
    return filter_short_segments(chunks, cfg.chunking.min_chunk_seconds)
