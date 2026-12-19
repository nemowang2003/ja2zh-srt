from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import srt


@dataclass(frozen=True)
class SubtitleSegment:
    index: int
    start: float
    end: float
    text: str


def read_subtitles(path: Path) -> list[SubtitleSegment]:
    if path.suffix.lower() != ".srt":
        raise ValueError(f"unsupported subtitle format: {path.suffix}")
    return read_srt(path)


def write_subtitles(segments: list[SubtitleSegment], path: Path) -> None:
    if path.suffix.lower() != ".srt":
        raise ValueError(f"unsupported subtitle format: {path.suffix}")
    write_srt(segments, path)


def read_srt(path: Path) -> list[SubtitleSegment]:
    segments = []
    try:
        for cue in srt.parse(path.read_text(encoding="utf-8-sig")):
            if cue.index is None or not cue.content.strip():
                raise ValueError(f"missing index or text in cue {len(segments) + 1}")
            segments.append(
                SubtitleSegment(
                    index=int(cue.index),
                    start=cue.start.total_seconds(),
                    end=cue.end.total_seconds(),
                    text=cue.content.strip(),
                )
            )
    except (srt.SRTParseError, ValueError, OverflowError) as exc:
        raise ValueError(f"invalid SRT {path}: {exc}") from exc
    if not segments:
        raise ValueError(f"no subtitles in {path}")
    return segments


def write_srt(segments: list[SubtitleSegment], path: Path) -> None:
    if not segments or any(not segment.text.strip() for segment in segments):
        raise ValueError(f"refusing to write empty subtitles or cues: {path}")
    subtitles = [
        srt.Subtitle(
            index=segment.index,
            start=timedelta(seconds=segment.start),
            end=timedelta(seconds=segment.end),
            content=segment.text.strip(),
        )
        for segment in segments
    ]
    content = srt.compose(subtitles, reindex=False)
    temporary = path.with_name(f".{uuid4().hex}.tmp")
    stream = temporary.open("x", encoding="utf-8")
    try:
        with stream:
            if path.is_file():
                temporary.chmod(path.stat().st_mode & 0o777)
            stream.write(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def bilingual_segments(
    source_segments: list[SubtitleSegment],
    translated_segments: list[SubtitleSegment],
    *,
    source_first: bool = True,
) -> list[SubtitleSegment]:
    if len(source_segments) != len(translated_segments):
        raise ValueError(
            f"subtitle count mismatch: {len(source_segments)} source, "
            f"{len(translated_segments)} translated"
        )

    segments: list[SubtitleSegment] = []
    for source, translated in zip(source_segments, translated_segments, strict=True):
        if source.index != translated.index:
            raise ValueError(
                f"subtitle index mismatch: source {source.index}, translated {translated.index}"
            )
        texts = [source.text.strip(), translated.text.strip()]
        if not source_first:
            texts.reverse()
        segments.append(
            SubtitleSegment(
                index=source.index,
                start=source.start,
                end=source.end,
                text="\n".join(text for text in texts if text),
            )
        )
    return segments
