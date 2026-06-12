"""Subtitle readability and timing helpers."""

from __future__ import annotations

import math
import re
from dataclasses import replace

from .config import (
    SUBTITLE_GAP_SECONDS,
    SUBTITLE_MAX_CHARS_PER_LINE,
    SUBTITLE_MAX_DURATION_SECONDS,
    SUBTITLE_MAX_LINES,
    SUBTITLE_MIN_DURATION_SECONDS,
)
from .models import TranscriptSegment


_SPACE_RE = re.compile(r"\s+")
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?。！？])\s+")
_THAI_RE = re.compile(r"[ก-๙]")
_THAI_BREAK_WORDS = (
    "และ",
    "หรือ",
    "เพราะ",
    "เพื่อ",
    "ที่",
    "ใน",
    "ของ",
    "กับ",
    "จาก",
    "เป็น",
    "คือ",
    "จะ",
    "ได้",
    "ให้",
    "ใช้",
    "แบบ",
    "ด้วย",
    "ครับ",
    "ค่ะ",
)
_THAI_COMBINING_MARKS = set("\u0e31\u0e34\u0e35\u0e36\u0e37\u0e38\u0e39\u0e3a\u0e47\u0e48\u0e49\u0e4a\u0e4b\u0e4c\u0e4d\u0e4e")
_THAI_LEADING_VOWELS = set("\u0e40\u0e41\u0e42\u0e43\u0e44")


def clean_subtitle_text(text: str) -> str:
    """Normalize whitespace without changing the spoken words."""
    return _SPACE_RE.sub(" ", text.replace("\r", " ").replace("\n", " ")).strip()


def _has_word_spaces(text: str) -> bool:
    return " " in text.strip()


def _split_long_token(token: str, limit: int) -> list[str]:
    if len(token) <= limit:
        return [token]
    if _THAI_RE.search(token):
        return _split_long_thai_token(token, limit)
    return [token[index : index + limit] for index in range(0, len(token), limit)]


def _split_long_thai_token(token: str, limit: int) -> list[str]:
    parts: list[str] = []
    remaining = token
    while len(remaining) > limit:
        lower_bound = max(8, int(limit * 0.55))
        upper_bound = min(len(remaining) - 1, int(limit * 1.15))
        candidates: list[int] = []
        for word in _THAI_BREAK_WORDS:
            start = remaining.find(word, lower_bound)
            while start != -1 and start <= upper_bound:
                candidates.append(start)
                start = remaining.find(word, start + len(word))
        safe_candidates = [position for position in candidates if _is_safe_thai_split(remaining, position)]
        if not safe_candidates:
            break
        split_at = min(safe_candidates, key=lambda pos: abs(pos - limit))
        parts.append(remaining[:split_at])
        remaining = remaining[split_at:]
    if remaining:
        parts.append(remaining)
    return parts


def _is_safe_thai_split(text: str, index: int) -> bool:
    if index <= 0 or index >= len(text):
        return False
    previous_char = text[index - 1]
    next_char = text[index]
    if next_char in _THAI_COMBINING_MARKS:
        return False
    if previous_char in _THAI_LEADING_VOWELS:
        return False
    return True


def wrap_subtitle_text(
    text: str,
    max_chars_per_line: int = SUBTITLE_MAX_CHARS_PER_LINE,
    max_lines: int = SUBTITLE_MAX_LINES,
) -> str:
    """Wrap one subtitle cue into one or two readable lines."""
    clean_text = clean_subtitle_text(text)
    if not clean_text:
        return ""

    if _THAI_RE.search(clean_text):
        return clean_text

    if not _has_word_spaces(clean_text):
        return "\n".join(_split_long_token(clean_text, max_chars_per_line))

    if max_lines == 2 and len(clean_text) <= max_chars_per_line * max_lines:
        words_for_split = clean_text.split(" ")
        best_lines: tuple[str, str] | None = None
        best_score: int | None = None
        for split_index in range(1, len(words_for_split)):
            left = " ".join(words_for_split[:split_index])
            right = " ".join(words_for_split[split_index:])
            if len(left) > max_chars_per_line or len(right) > max_chars_per_line:
                continue
            score = abs(len(left) - len(right))
            if best_score is None or score < best_score:
                best_score = score
                best_lines = (left, right)
        if best_lines:
            return "\n".join(best_lines)

    words: list[str] = []
    for token in clean_text.split(" "):
        words.extend(_split_long_token(token, max_chars_per_line))

    lines: list[str] = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars_per_line:
            current = candidate
            continue
        if current:
            lines.append(current)
        current = word
    if current and len(lines) < max_lines:
        lines.append(current)
    elif current:
        lines.append(current)
    return "\n".join(lines)


def _split_text_chunks(text: str, max_chars: int) -> list[str]:
    text = clean_subtitle_text(text)
    if len(text) <= max_chars:
        return [text] if text else []
    if _THAI_RE.search(text):
        return [text]

    sentence_parts = [part.strip() for part in _SENTENCE_BOUNDARY_RE.split(text) if part.strip()]
    if len(sentence_parts) > 1 and all(len(part) <= max_chars for part in sentence_parts):
        return sentence_parts

    if not _has_word_spaces(text):
        if _THAI_RE.search(text):
            return [text]
        return _split_long_token(text, max_chars)

    chunks: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
        current = word
    if current:
        chunks.append(current)
    return chunks


def _split_words_balanced(text: str, chunk_count: int) -> list[str]:
    words = text.split(" ")
    if chunk_count <= 1 or len(words) <= 1:
        return [text]

    total_chars = sum(len(word) for word in words) + max(0, len(words) - 1)
    target_chars = max(1, math.ceil(total_chars / chunk_count))
    chunks: list[str] = []
    current_words: list[str] = []
    current_len = 0

    for index, word in enumerate(words):
        remaining_words = len(words) - index
        remaining_chunks = chunk_count - len(chunks)
        word_len = len(word) if not current_words else len(word) + 1
        should_close = (
            current_words
            and current_len + word_len > target_chars
            and remaining_words >= remaining_chunks
            and len(chunks) < chunk_count - 1
        )
        if should_close:
            chunks.append(" ".join(current_words))
            current_words = [word]
            current_len = len(word)
        else:
            current_words.append(word)
            current_len += word_len

    if current_words:
        chunks.append(" ".join(current_words))
    return [chunk for chunk in chunks if chunk]


def _split_segment(segment: TranscriptSegment) -> list[TranscriptSegment]:
    text = clean_subtitle_text(segment.text)
    if not text:
        return []

    duration = max(0.0, segment.end_seconds - segment.start_seconds)
    max_chars = SUBTITLE_MAX_CHARS_PER_LINE * SUBTITLE_MAX_LINES
    chunks = _split_text_chunks(text, max_chars)
    duration_chunks = max(1, math.ceil(duration / SUBTITLE_MAX_DURATION_SECONDS)) if duration > SUBTITLE_MAX_DURATION_SECONDS and len(text) > max_chars else 1
    target_chunks = max(len(chunks), duration_chunks)

    if target_chunks > len(chunks) and _has_word_spaces(text) and not _THAI_RE.search(text):
        chunks = _split_words_balanced(text, target_chunks)

    if len(chunks) <= 1:
        return [replace(segment, text=text, end_seconds=max(segment.start_seconds, segment.end_seconds))]

    chunk_duration = duration / len(chunks) if duration > 0 else 0.0
    split_segments: list[TranscriptSegment] = []
    current_start = segment.start_seconds
    for index, chunk in enumerate(chunks):
        current_end = segment.end_seconds if index == len(chunks) - 1 else current_start + chunk_duration
        split_segments.append(replace(segment, start_seconds=current_start, end_seconds=current_end, text=chunk))
        current_start = current_end
    return split_segments


def normalize_subtitle_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Return readable subtitle cues while preserving Whisper start times."""
    expanded: list[TranscriptSegment] = []
    for segment in segments:
        expanded.extend(_split_segment(segment))

    normalized: list[TranscriptSegment] = []
    for index, segment in enumerate(expanded):
        start = max(0.0, segment.start_seconds)
        end = max(start, segment.end_seconds)
        next_start = None
        if index + 1 < len(expanded):
            next_start = max(0.0, expanded[index + 1].start_seconds)

        if next_start is not None and end + SUBTITLE_GAP_SECONDS > next_start:
            gap_cap = next_start - SUBTITLE_GAP_SECONDS
            if gap_cap > start:
                end = min(end, gap_cap)
            else:
                end = min(end, max(start, next_start))
        elif next_start is None and end <= start:
            end = start + SUBTITLE_MIN_DURATION_SECONDS

        normalized_segment = replace(
            segment,
            segment_id=len(normalized) + 1,
            start_seconds=start,
            end_seconds=end,
            text=clean_subtitle_text(segment.text),
        )
        normalized.append(normalized_segment)
    return normalized


def clamp_segments_to_duration(segments: list[TranscriptSegment], duration_seconds: float | None) -> list[TranscriptSegment]:
    """Keep subtitle timestamps inside the source media duration."""
    if duration_seconds is None or duration_seconds <= 0:
        return segments

    clamped: list[TranscriptSegment] = []
    for segment in segments:
        start = max(0.0, min(segment.start_seconds, duration_seconds))
        end = max(start, min(segment.end_seconds, duration_seconds))
        if start >= duration_seconds and end <= start:
            continue
        clamped.append(
            replace(
                segment,
                segment_id=len(clamped) + 1,
                start_seconds=start,
                end_seconds=end,
            )
        )
    return clamped
