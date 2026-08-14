from __future__ import annotations

from .models import Segment


def intersect_segments(speech: list[Segment], diarized: list[Segment]) -> list[Segment]:
    result: list[Segment] = []
    for speech_seg in speech:
        for dia_seg in diarized:
            start = max(speech_seg.start, dia_seg.start)
            end = min(speech_seg.end, dia_seg.end)
            if end > start:
                result.append(Segment(start=start, end=end, speaker=dia_seg.speaker))
    return sorted(result, key=lambda item: (item.start, item.end, item.speaker or ""))


def merge_segments(segments: list[Segment], max_gap: float) -> list[Segment]:
    if not segments:
        return []
    ordered = sorted(segments, key=lambda item: (item.start, item.end))
    merged = [ordered[0]]
    for segment in ordered[1:]:
        last = merged[-1]
        same_speaker = last.speaker == segment.speaker
        close_enough = segment.start - last.end <= max_gap
        if same_speaker and close_enough:
            merged[-1] = Segment(start=last.start, end=max(last.end, segment.end), speaker=last.speaker)
        else:
            merged.append(segment)
    return merged


def split_long_segments(segments: list[Segment], max_duration: float) -> list[Segment]:
    output: list[Segment] = []
    for segment in segments:
        cursor = segment.start
        while segment.end - cursor > max_duration:
            output.append(Segment(start=cursor, end=cursor + max_duration, speaker=segment.speaker))
            cursor += max_duration
        if segment.end > cursor:
            output.append(Segment(start=cursor, end=segment.end, speaker=segment.speaker))
    return output


def filter_short_segments(segments: list[Segment], min_duration: float) -> list[Segment]:
    return [segment for segment in segments if segment.duration >= min_duration]


def count_speakers(segments: list[Segment]) -> int:
    speakers = {segment.speaker for segment in segments if segment.speaker}
    return len(speakers) if speakers else 0
