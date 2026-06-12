"""Timestamp and transcript formatting helpers."""

from __future__ import annotations

from .models import TranscriptSegment
from .subtitle_quality import wrap_subtitle_text


def _split_seconds(seconds: float) -> tuple[int, int, int, int]:
    safe_seconds = max(0.0, float(seconds))
    milliseconds_total = int(round(safe_seconds * 1000))
    hours, remainder = divmod(milliseconds_total, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, milliseconds = divmod(remainder, 1000)
    return hours, minutes, secs, milliseconds


def format_timestamp_hms(seconds: float) -> str:
    """Format seconds as HH:MM:SS."""
    hours, minutes, secs, _ = _split_seconds(seconds)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_timestamp_srt(seconds: float) -> str:
    """Format seconds as an SRT timestamp."""
    hours, minutes, secs, milliseconds = _split_seconds(seconds)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def format_timestamp_vtt(seconds: float) -> str:
    """Format seconds as a WebVTT timestamp."""
    hours, minutes, secs, milliseconds = _split_seconds(seconds)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}"


def table_row(segment: TranscriptSegment) -> tuple[str, str, str, str, str]:
    """Return table-ready string values for a transcript segment."""
    return (
        str(segment.segment_id),
        format_timestamp_vtt(segment.start_seconds),
        format_timestamp_vtt(segment.end_seconds),
        segment.text,
        segment.translation_text,
    )


def preview_text(segments: list[TranscriptSegment]) -> str:
    """Build a subtitle-like preview for the transcript panel."""
    lines: list[str] = []
    for segment in segments:
        lines.append(f"[{format_timestamp_hms(segment.start_seconds)}]")
        wrapped_text = subtitle_text(segment) or segment.text
        for text_line in wrapped_text.splitlines() or [segment.text]:
            lines.append(f"    {text_line}")
        if segment.translation_text:
            lines.append(f"    Translation: {segment.translation_text}")
    return "\n".join(lines)


def subtitle_text(segment: TranscriptSegment) -> str:
    """Return line-wrapped text for subtitle file formats."""
    return wrap_subtitle_text(segment.text)
