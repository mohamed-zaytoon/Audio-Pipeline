from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .downloader import download_playlist
from .env import load_default_env
from .processor import process_downloads
from .utils import configure_ffmpeg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="audio_pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "download", "process"):
        sub = subparsers.add_parser(name)
        sub.add_argument("--config", default="config.json", type=Path)

    args = parser.parse_args(argv)
    load_default_env(args.config)
    cfg = load_config(args.config)
    configure_ffmpeg(cfg.ffmpeg_path)

    if args.command in {"run", "download"}:
        items = download_playlist(cfg)
        print(f"Downloaded/discovered {len(items)} audio item(s) in {cfg.output_dir}")
    if args.command in {"run", "process"}:
        outputs = process_downloads(cfg)
        print(f"Processed {len(outputs)} audio item(s)")
    return 0
