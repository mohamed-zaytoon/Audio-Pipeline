import json

import pytest

from audio_pipeline.config import load_config


def test_load_config_defaults(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"playlist_url": "https://example.com/playlist"}), encoding="utf-8")

    cfg = load_config(path)

    assert cfg.output_dir.name == "output"
    assert cfg.sample_rate == 16000
    assert cfg.ffmpeg_path is None
    assert cfg.separation.backend == "hybrid"
    assert cfg.youtube.write_transcript is True
    assert cfg.youtube.js_runtime == "node"
    assert cfg.youtube.cookies_file is None
    assert cfg.youtube.force_ipv4 is True


def test_invalid_backend_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"playlist_url": "x", "separation": {"backend": "bad"}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="separation.backend"):
        load_config(path)
