from audio_pipeline.config import PipelineConfig
from audio_pipeline.models import AudioItem, Segment
from audio_pipeline.processor import process_item


def test_process_item_writes_expected_structure(monkeypatch, tmp_path):
    root = tmp_path / "VIDEO_ID"
    original = root / "original"
    original.mkdir(parents=True)
    audio = original / "audio.wav"
    audio.write_bytes(b"fake-wav")
    metadata = root / "metadata.json"
    metadata.write_text("{}", encoding="utf-8")
    item = AudioItem("VIDEO_ID", root, audio, metadata)
    cfg = PipelineConfig(playlist_url="x", output_dir=tmp_path)

    def fake_separate(item, cfg):
        dialogue = item.root / "separated" / "dialogue"
        music = item.root / "separated" / "music"
        sfx = item.root / "separated" / "sound_effects"
        for path in (dialogue, music, sfx):
            path.mkdir(parents=True, exist_ok=True)
        (dialogue / "dialogue_raw.wav").write_bytes(b"dialogue")
        (music / "music.wav").write_bytes(b"music")
        (sfx / "sound_effects.wav").write_bytes(b"sfx")
        return {}

    monkeypatch.setattr(
        "audio_pipeline.processor.ffmpeg_normalize",
        lambda _input, output, _sample_rate: output.write_bytes(b"normalized"),
    )
    monkeypatch.setattr("audio_pipeline.processor.separate_audio", fake_separate)
    monkeypatch.setattr("audio_pipeline.processor.detect_speech", lambda *args, **kwargs: [Segment(1.0, 3.0)])
    monkeypatch.setattr("audio_pipeline.processor.diarize", lambda *args, **kwargs: [Segment(1.0, 3.0, "SPEAKER_00")])
    monkeypatch.setattr(
        "audio_pipeline.processor.ffmpeg_extract",
        lambda _input, output, _start, _end: output.write_bytes(b"chunk"),
    )

    process_item(item, cfg)

    assert (root / "segments.json").exists()
    assert (root / "chunking_dir" / "speakers_01" / "000001.000-000003.000.wav").exists()
