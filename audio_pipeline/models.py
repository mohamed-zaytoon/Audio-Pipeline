from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    speaker: str | None = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, float | str | None]:
        return {"start": self.start, "end": self.end, "speaker": self.speaker}


@dataclass(frozen=True)
class AudioItem:
    item_id: str
    root: Path
    audio_path: Path
    metadata_path: Path
