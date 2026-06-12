"""Transcript export functions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .formatters import format_timestamp_hms, format_timestamp_srt, format_timestamp_vtt, subtitle_text
from .models import TranscriptSegment
from .utils import UserFacingError


class ExportError(UserFacingError):
    """Raised when transcript export fails."""


def _ensure_segments(segments: list[TranscriptSegment]) -> None:
    if not segments:
        raise ExportError("There are no transcript segments to export.")


def export_txt(segments: list[TranscriptSegment], path: Path) -> Path:
    """Export transcript as plain text."""
    _ensure_segments(segments)
    lines = [f"[{format_timestamp_hms(segment.start_seconds)}] {segment.text}" for segment in segments]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_srt(segments: list[TranscriptSegment], path: Path) -> Path:
    """Export transcript as SubRip subtitles."""
    _ensure_segments(segments)
    blocks = []
    for segment in segments:
        blocks.append(
            "\n".join(
                [
                    str(segment.segment_id),
                    f"{format_timestamp_srt(segment.start_seconds)} --> {format_timestamp_srt(segment.end_seconds)}",
                    subtitle_text(segment),
                ]
            )
        )
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")
    return path


def export_vtt(segments: list[TranscriptSegment], path: Path) -> Path:
    """Export transcript as WebVTT subtitles."""
    _ensure_segments(segments)
    blocks = ["WEBVTT", ""]
    for segment in segments:
        blocks.append(
            "\n".join(
                [
                    f"{format_timestamp_vtt(segment.start_seconds)} --> {format_timestamp_vtt(segment.end_seconds)}",
                    subtitle_text(segment),
                ]
            )
        )
        blocks.append("")
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def export_csv(segments: list[TranscriptSegment], path: Path) -> Path:
    """Export transcript as CSV."""
    _ensure_segments(segments)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "segment_id",
                "start_seconds",
                "end_seconds",
                "start_timestamp",
                "end_timestamp",
                "text",
            ],
        )
        writer.writeheader()
        for segment in segments:
            writer.writerow(
                {
                    "segment_id": segment.segment_id,
                    "start_seconds": f"{segment.start_seconds:.3f}",
                    "end_seconds": f"{segment.end_seconds:.3f}",
                    "start_timestamp": format_timestamp_vtt(segment.start_seconds),
                    "end_timestamp": format_timestamp_vtt(segment.end_seconds),
                    "text": segment.text,
                }
            )
    return path


def export_json(segments: list[TranscriptSegment], path: Path) -> Path:
    """Export transcript as UTF-8 JSON."""
    _ensure_segments(segments)
    payload = [
        {
            "segment_id": segment.segment_id,
            "start_seconds": segment.start_seconds,
            "end_seconds": segment.end_seconds,
            "text": segment.text,
        }
        for segment in segments
    ]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def export_transcript(segments: list[TranscriptSegment], path: Path, export_format: str) -> Path:
    """Export transcript using a format label from the UI."""
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = export_format.upper()
    exporters = {
        "TXT": export_txt,
        "SRT": export_srt,
        "VTT": export_vtt,
        "CSV": export_csv,
        "JSON": export_json,
    }
    try:
        return exporters[normalized](segments, path)
    except KeyError as exc:
        raise ExportError(f"Unsupported export format: {export_format}") from exc
    except OSError as exc:
        raise ExportError(f"Could not write export file.\n\nDetails: {exc}") from exc
