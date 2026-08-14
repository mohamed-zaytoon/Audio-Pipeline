from audio_pipeline.config import ChunkingConfig, PipelineConfig
from audio_pipeline.models import Segment
from audio_pipeline.processor import build_chunks
from audio_pipeline.segments import count_speakers, intersect_segments, merge_segments, split_long_segments
from audio_pipeline.utils import chunk_filename


def test_chunk_filename_uses_original_timestamps():
    assert chunk_filename(12.35, 18.92) == "000012.350-000018.920.wav"


def test_intersect_speech_and_diarization():
    speech = [Segment(1.0, 5.0)]
    diarized = [Segment(0.0, 2.0, "SPEAKER_00"), Segment(3.0, 6.0, "SPEAKER_01")]

    result = intersect_segments(speech, diarized)

    assert result == [Segment(1.0, 2.0, "SPEAKER_00"), Segment(3.0, 5.0, "SPEAKER_01")]


def test_merge_same_speaker_close_gap_only():
    segments = [
        Segment(0.0, 1.0, "A"),
        Segment(1.2, 2.0, "A"),
        Segment(2.1, 3.0, "B"),
    ]

    assert merge_segments(segments, max_gap=0.3) == [Segment(0.0, 2.0, "A"), Segment(2.1, 3.0, "B")]


def test_split_long_segments():
    assert split_long_segments([Segment(0.0, 5.0, "A")], max_duration=2.0) == [
        Segment(0.0, 2.0, "A"),
        Segment(2.0, 4.0, "A"),
        Segment(4.0, 5.0, "A"),
    ]


def test_build_chunks_filters_and_counts_speakers():
    cfg = PipelineConfig(
        playlist_url="x",
        chunking=ChunkingConfig(min_chunk_seconds=0.5, max_chunk_seconds=3.0, merge_gap_seconds=0.25),
    )

    chunks = build_chunks(
        [Segment(0.0, 10.0)],
        [Segment(0.0, 0.2, "A"), Segment(1.0, 2.0, "A"), Segment(4.0, 8.0, "B")],
        cfg,
    )

    assert chunks == [Segment(1.0, 2.0, "A"), Segment(4.0, 7.0, "B"), Segment(7.0, 8.0, "B")]
    assert count_speakers(chunks) == 2
