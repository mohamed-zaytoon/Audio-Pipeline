from audio_pipeline.downloader import _parse_vtt_cues


def test_parse_vtt_cues(tmp_path):
    path = tmp_path / "subtitle.vtt"
    path.write_text(
        "WEBVTT\n\n00:00:01.000 --> 00:00:02.500\nمرحبا\n\n00:00:03.000 --> 00:00:04.000\nكيف الحال\n",
        encoding="utf-8",
    )

    assert _parse_vtt_cues(path) == [
        {"start": 1.0, "end": 2.5, "text": "مرحبا"},
        {"start": 3.0, "end": 4.0, "text": "كيف الحال"},
    ]
