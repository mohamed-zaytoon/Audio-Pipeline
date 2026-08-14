import os

from audio_pipeline.env import load_env_file


def test_load_env_file_sets_missing_values(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    path = tmp_path / ".env"
    path.write_text("HF_TOKEN='abc123'\nEMPTY=\n# comment\n", encoding="utf-8")

    loaded = load_env_file(path)

    assert loaded["HF_TOKEN"] == "abc123"
    assert os.environ["HF_TOKEN"] == "abc123"
    assert os.environ["EMPTY"] == ""


def test_load_env_file_does_not_override_by_default(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "existing")
    path = tmp_path / ".env"
    path.write_text("HF_TOKEN=new\n", encoding="utf-8")

    load_env_file(path)

    assert os.environ["HF_TOKEN"] == "existing"
