"""Transcript post-processing helpers."""

from __future__ import annotations

from dataclasses import replace

from .models import TranscriptSegment
from .utils import UserFacingError


def parse_replacements(raw_text: str) -> list[tuple[str, str]]:
    """Parse replacement rules from lines formatted as wrong => correct."""
    replacements: list[tuple[str, str]] = []

    for line_number, raw_line in enumerate(raw_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if "=>" in line:
            wrong, correct = line.split("=>", 1)
        elif "->" in line:
            wrong, correct = line.split("->", 1)
        else:
            raise UserFacingError(
                f"Replacement rule on line {line_number} is invalid. Use this format: wrong => correct"
            )

        wrong = wrong.strip()
        correct = correct.strip()
        if not wrong:
            raise UserFacingError(f"Replacement rule on line {line_number} has an empty source text.")
        replacements.append((wrong, correct))

    return replacements


def apply_replacements_to_text(text: str, replacements: list[tuple[str, str]]) -> str:
    """Apply literal text replacements in order."""
    updated = text
    for wrong, correct in replacements:
        updated = updated.replace(wrong, correct)
    return updated


def apply_replacements(
    segments: list[TranscriptSegment],
    replacements: list[tuple[str, str]],
) -> list[TranscriptSegment]:
    """Return new transcript segments after applying replacement rules."""
    if not replacements:
        return segments

    return [replace(segment, text=apply_replacements_to_text(segment.text, replacements)) for segment in segments]
