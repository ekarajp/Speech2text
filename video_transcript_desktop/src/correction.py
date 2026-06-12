"""Context-aware transcript correction pipeline."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, replace

from .glossary import GlossaryEntry
from .llm_providers import BaseLLMProvider, LLMProviderError, LLMRequestTimeoutError
from .models import TranscriptSegment
from .text_utils import normalize_digits
from .utils import UserFacingError

logger = logging.getLogger(__name__)

CORRECTION_MODES = ("Conservative", "Balanced", "Aggressive")
TOPICS = ("General", "Science", "Engineering", "Documentary", "Casual")
LLM_CONTEXT_RADIUS = 4
COMMON_THAI_CONFUSIONS = {
    "อาวาการ": "อวกาศ",
    "เอวากาศ": "อวกาศ",
    "จักกระวาล": "จักรวาล",
    "ดวงอาทิต": "ดวงอาทิตย์",
    "กาลาแล็กซี่": "กาแล็กซี",
}
TOKEN_PATTERN = re.compile(r"[A-Za-z]+|[0-9]+|[ก-๙]+", flags=re.UNICODE)


@dataclass(frozen=True)
class CorrectionOptions:
    mode: str = "Conservative"
    topic: str = "General"
    use_glossary: bool = True
    use_llm: bool = False
    suspicious_only: bool = True
    preserve_names: bool = True
    preserve_technical_terms: bool = True


@dataclass(frozen=True)
class CorrectionSuggestion:
    segment_index: int
    start_seconds: float
    end_seconds: float
    original_text: str
    suggested_text: str
    final_text: str
    confidence: float | None
    reason: str
    source: str = "rule"

    @property
    def changed(self) -> bool:
        return self.original_text.strip() != self.suggested_text.strip()


class LLMOutputFormatError(UserFacingError):
    """Raised when the provider replies but not in the JSON format the app expects."""


def _extract_tokens(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text)


def _replace_token_once(text: str, original: str, replacement: str) -> str:
    pattern = re.compile(rf"(?<![A-Za-z0-9ก-๙]){re.escape(original)}(?![A-Za-z0-9ก-๙])")
    return pattern.sub(replacement, text, count=1)


def _levenshtein_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    previous = list(range(len(right) + 1))
    for row, left_char in enumerate(left, start=1):
        current = [row]
        for column, right_char in enumerate(right, start=1):
            insert_cost = current[column - 1] + 1
            delete_cost = previous[column] + 1
            replace_cost = previous[column - 1] + (0 if left_char == right_char else 1)
            current.append(min(insert_cost, delete_cost, replace_cost))
        previous = current
    return previous[-1]


def _fuzzy_distance_limit(token: str) -> int:
    if len(token) >= 10:
        return 3
    if len(token) >= 6:
        return 2
    return 1


def _apply_glossary(text: str, entries: list[GlossaryEntry]) -> tuple[str, list[str]]:
    updated = text
    changed_terms: list[str] = []
    for entry in entries:
        if entry.wrong_form and entry.wrong_form in updated:
            updated = updated.replace(entry.wrong_form, entry.correct_form)
            changed_terms.append(f"{entry.wrong_form} -> {entry.correct_form}")
    return updated, changed_terms


def _apply_common_confusions(text: str) -> tuple[str, list[str]]:
    updated = text
    changed_terms: list[str] = []
    for wrong_form, correct_form in COMMON_THAI_CONFUSIONS.items():
        if wrong_form in updated:
            updated = updated.replace(wrong_form, correct_form)
            changed_terms.append(f"{wrong_form} -> {correct_form}")
    return updated, changed_terms


def _apply_fuzzy_glossary(text: str, entries: list[GlossaryEntry]) -> tuple[str, list[str]]:
    updated = text
    changed_terms: list[str] = []
    for token in _extract_tokens(text):
        if len(token) < 4:
            continue
        token_folded = token.casefold()
        for entry in entries:
            correct_form = entry.correct_form.strip()
            if not correct_form or token == correct_form:
                continue
            distance = _levenshtein_distance(token_folded, correct_form.casefold())
            if distance > _fuzzy_distance_limit(token):
                continue
            updated_once = _replace_token_once(updated, token, correct_form)
            if updated_once != updated:
                updated = updated_once
                changed_terms.append(f"fuzzy glossary: {token} -> {correct_form}")
                break
    return updated, changed_terms


def is_suspicious_segment(segment: TranscriptSegment, glossary: list[GlossaryEntry]) -> tuple[bool, list[str]]:
    if segment.is_locked:
        return False, []
    text = segment.text.strip()
    reasons: list[str] = []
    if not text:
        reasons.append("empty text")
    if segment.confidence is not None and segment.confidence < 0.55:
        reasons.append("low confidence")
    if len(text) <= 2:
        reasons.append("very short segment")
    if len(text) > 220:
        reasons.append("very long segment")
    if re.search(r"\b(\w+)(\s+\1){1,}\b", text, flags=re.IGNORECASE):
        reasons.append("repeated word")
    if re.search(r"[^\w\sก-๙.,!?;:'\"()\\/-]", text):
        reasons.append("unusual characters")
    if any(entry.wrong_form and entry.wrong_form in text for entry in glossary):
        reasons.append("matches glossary wrong form")
    fuzzy_text, fuzzy_terms = _apply_fuzzy_glossary(text, glossary)
    if fuzzy_text != text and fuzzy_terms:
        reasons.append("close to glossary term")
    confusion_text, confusion_terms = _apply_common_confusions(text)
    if confusion_text != text and confusion_terms:
        reasons.append("matches common ASR confusion")
    return bool(reasons), reasons


def build_rule_based_suggestions(
    segments: list[TranscriptSegment],
    glossary: list[GlossaryEntry],
    options: CorrectionOptions,
) -> list[CorrectionSuggestion]:
    suggestions: list[CorrectionSuggestion] = []
    for segment in segments:
        suspicious, reasons = is_suspicious_segment(segment, glossary)
        suggested_text = segment.text
        changed_terms: list[str] = []

        suggested_text, confusion_terms = _apply_common_confusions(suggested_text)
        changed_terms.extend(confusion_terms)
        if options.use_glossary:
            suggested_text, glossary_terms = _apply_glossary(suggested_text, glossary)
            changed_terms.extend(glossary_terms)
            suggested_text, fuzzy_terms = _apply_fuzzy_glossary(suggested_text, glossary)
            changed_terms.extend(fuzzy_terms)

        if options.suspicious_only and not suspicious and not changed_terms:
            continue
        reason_parts = reasons + ([", ".join(changed_terms)] if changed_terms else [])
        if suggested_text != segment.text or reason_parts:
            suggestions.append(
                CorrectionSuggestion(
                    segment_index=segment.segment_id,
                    start_seconds=segment.start_seconds,
                    end_seconds=segment.end_seconds,
                    original_text=segment.text,
                    suggested_text=normalize_digits(suggested_text),
                    final_text=normalize_digits(suggested_text),
                    confidence=0.92 if changed_terms else segment.confidence,
                    reason="; ".join(reason_parts) or "heuristic suspicious segment",
                    source="rule",
                )
            )
    logger.info("Rule correction found %s suggestion(s)", len(suggestions))
    return suggestions


def _context_window(segments: list[TranscriptSegment], index: int) -> dict:
    before = segments[max(0, index - LLM_CONTEXT_RADIUS) : index]
    after = segments[index + 1 : index + LLM_CONTEXT_RADIUS + 1]
    current = segments[index]
    return {
        "before": [{"index": s.segment_id, "text": s.text} for s in before],
        "segment": {"index": current.segment_id, "start": current.start_seconds, "end": current.end_seconds, "text": current.text},
        "after": [{"index": s.segment_id, "text": s.text} for s in after],
    }


def _build_prompt(contexts: list[dict], glossary: list[GlossaryEntry], options: CorrectionOptions) -> str:
    glossary_rows = [
        {"wrong_form": entry.wrong_form, "correct_form": entry.correct_form, "note": entry.note, "scope": entry.scope}
        for entry in glossary
    ]
    policy = {
        "mode": options.mode,
        "topic": options.topic,
        "preserve_names": options.preserve_names,
        "preserve_technical_terms": options.preserve_technical_terms,
        "rules": [
            "Act as a careful ASR subtitle proofreader for Thai, English, and mixed Thai/English transcripts.",
            "Find words, names, brand names, technical terms, or short phrases that are likely wrong for the surrounding context, topic, glossary, or common ASR mistakes.",
            "Review every segment in contexts. Do not skip a segment just because it was not pre-flagged by heuristics.",
            "Catch errors even when the wrong text is made of valid words but is contextually unlikely, especially phonetic ASR renderings of names, brands, and technical terms.",
            "Correct only likely ASR/subtitle mistakes. Do not translate the transcript.",
            "Prefer the smallest possible edit that makes the segment fit the context.",
            "suggested_text must be the full corrected text for that segment, not only the changed phrase.",
            "Do not rewrite the whole sentence unless mode is Aggressive and the original is clearly broken.",
            "Preserve meaning and timestamps.",
            "preserve_names means do not invent unknown names; it does not mean leaving an obvious misrecognized proper noun unchanged.",
            "preserve_technical_terms means keep valid technical terms; it does not mean leaving an obvious misrecognized technical term unchanged.",
            "In Conservative mode, keep changes minimal and leave uncertain text unchanged.",
            "In Balanced mode, correct likely contextual misspellings and likely phonetic ASR mistakes when the surrounding context supports the replacement.",
            "In Aggressive mode, also fix broken phrasing if it is clearly caused by ASR.",
            "If a segment is plausible as-is, do not return it.",
        ],
    }
    return json.dumps(
        {
            "task": "detect contextually wrong subtitle words and suggest minimal corrections",
            "policy": policy,
            "glossary": glossary_rows,
            "common_confusions": COMMON_THAI_CONFUSIONS,
            "contexts": contexts,
            "required_output": {
                "suggestions": [
                    {
                        "segment_index": "integer",
                        "original_text": "string",
                        "suspected_phrase": "string",
                        "replacement_phrase": "string",
                        "suggested_text": "string",
                        "reason": "string",
                        "confidence": "number 0..1",
                        "changed_terms": ["string"],
                    }
                ]
            },
        },
        ensure_ascii=False,
    )


def _extract_json(text: str) -> dict:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("LLM returned an empty response.")
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```$", "", cleaned).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        parsed = _extract_embedded_json_object(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("LLM output root must be a JSON object.")
    return parsed


def _extract_embedded_json_object(text: str) -> dict:
    decoder = json.JSONDecoder()
    candidates: list[dict] = []
    last_error: json.JSONDecodeError | None = None

    for match in re.finditer(r"\{", text):
        try:
            parsed, _ = decoder.raw_decode(text[match.start() :])
        except json.JSONDecodeError as exc:
            last_error = exc
            continue
        if isinstance(parsed, dict):
            candidates.append(parsed)

    for candidate in reversed(candidates):
        if "suggestions" in candidate:
            return candidate
    if candidates:
        return candidates[-1]
    if last_error is not None:
        raise last_error
    raise ValueError("LLM response did not contain a JSON object.")


def build_llm_suggestions(
    segments: list[TranscriptSegment],
    glossary: list[GlossaryEntry],
    options: CorrectionOptions,
    provider: BaseLLMProvider,
) -> list[CorrectionSuggestion]:
    candidates = _candidate_indexes(segments, glossary, options)
    if not candidates:
        return []

    max_chars = max(1000, provider.settings.context_window_max_chars)
    min_chars = max(1000, min(provider.settings.context_window_min_chars, max_chars))
    overlap_chars = min(max(0, provider.settings.context_window_overlap_chars), max(0, min_chars - 1000))

    logger.info(
        "Calling %s for %s transcript segment(s), mode=%s, context_max=%s, context_min=%s, overlap=%s",
        provider.name,
        len(candidates),
        options.mode,
        max_chars,
        min_chars,
        overlap_chars,
    )

    suggestions: list[CorrectionSuggestion] = []
    pending_batches = _build_candidate_batches(candidates, segments, max_chars, overlap_chars)
    while pending_batches:
        batch = pending_batches.pop(0)
        suggestions.extend(_request_llm_batch(batch, segments, glossary, options, provider, max_chars, min_chars))

    unique: dict[int, CorrectionSuggestion] = {}
    for suggestion in suggestions:
        unique[suggestion.segment_index] = suggestion
    return list(unique.values())


def _candidate_indexes(
    segments: list[TranscriptSegment],
    glossary: list[GlossaryEntry],
    options: CorrectionOptions,
) -> list[int]:
    available = [row for row, segment in enumerate(segments) if not segment.is_locked and segment.text.strip()]
    if not options.suspicious_only or options.use_llm:
        return available

    selected: set[int] = set()
    for row in available:
        suspicious, _ = is_suspicious_segment(segments[row], glossary)
        if not suspicious and not _segment_needs_context_review(segments[row], glossary):
            continue
        selected.add(row)
        if row - 1 >= 0 and not segments[row - 1].is_locked and segments[row - 1].text.strip():
            selected.add(row - 1)
        if row + 1 < len(segments) and not segments[row + 1].is_locked and segments[row + 1].text.strip():
            selected.add(row + 1)

    return sorted(selected)


def _segment_needs_context_review(segment: TranscriptSegment, glossary: list[GlossaryEntry]) -> bool:
    tokens = _extract_tokens(segment.text)
    thai_tokens = [token for token in tokens if re.search(r"[ก-๙]", token)]
    if any(token in COMMON_THAI_CONFUSIONS for token in tokens):
        return True
    if any(len(token) >= 5 for token in thai_tokens):
        return True
    glossary_terms = [entry.correct_form for entry in glossary if entry.correct_form.strip()]
    for token in thai_tokens:
        if len(token) < 4:
            continue
        token_folded = token.casefold()
        for glossary_term in glossary_terms:
            distance = _levenshtein_distance(token_folded, glossary_term.casefold())
            if 0 < distance <= _fuzzy_distance_limit(token):
                return True
    return False


def _request_llm_batch(
    candidate_indexes: list[int],
    segments: list[TranscriptSegment],
    glossary: list[GlossaryEntry],
    options: CorrectionOptions,
    provider: BaseLLMProvider,
    max_chars: int,
    min_chars: int,
) -> list[CorrectionSuggestion]:
    contexts = [_context_window(segments, index) for index in candidate_indexes]
    prompt = _build_prompt(contexts, glossary if options.use_glossary else [], options)

    last_error: Exception | None = None
    for _ in range(2):
        try:
            response = provider.complete_json(prompt)
            parsed = _extract_json(response.text)
            return _parse_llm_suggestions(parsed, segments)
        except LLMRequestTimeoutError as exc:
            last_error = exc
            break
        except (json.JSONDecodeError, ValueError, KeyError, TypeError, LLMProviderError) as exc:
            last_error = exc
            prompt += "\nPrevious output was invalid. Return only a JSON object with a suggestions array."

    if isinstance(last_error, LLMRequestTimeoutError):
        estimated_size = _estimate_contexts_size(candidate_indexes, segments)
        if estimated_size > min_chars and len(candidate_indexes) > 1:
            reduced_limit = max(min_chars, min(max_chars, max(min_chars, estimated_size // 2)))
            smaller_batches = _build_candidate_batches(candidate_indexes, segments, reduced_limit, 0)
            if len(smaller_batches) > 1:
                reduced: list[CorrectionSuggestion] = []
                for smaller_batch in smaller_batches:
                    reduced.extend(_request_llm_batch(smaller_batch, segments, glossary, options, provider, reduced_limit, min_chars))
                return reduced
        raise last_error

    raise LLMOutputFormatError(f"Could not parse LLM correction response.\n\nDetails: {last_error}") from last_error


def _estimate_contexts_size(candidate_indexes: list[int], segments: list[TranscriptSegment]) -> int:
    return sum(_context_size_for_index(segments, index) for index in candidate_indexes)


def _context_size_for_index(segments: list[TranscriptSegment], index: int) -> int:
    return len(json.dumps(_context_window(segments, index), ensure_ascii=False))


def _build_candidate_batches(
    candidate_indexes: list[int],
    segments: list[TranscriptSegment],
    char_limit: int,
    overlap_chars: int,
) -> list[list[int]]:
    if not candidate_indexes:
        return []

    batches: list[list[int]] = []
    batch: list[int] = []
    batch_chars = 0
    overlap_limit = max(0, overlap_chars)

    for index in candidate_indexes:
        context_chars = _context_size_for_index(segments, index)
        if batch and batch_chars + context_chars > char_limit:
            batches.append(batch)
            if overlap_limit > 0:
                overlap_batch: list[int] = []
                overlap_chars_used = 0
                for previous_index in reversed(batch):
                    previous_chars = _context_size_for_index(segments, previous_index)
                    if overlap_batch and overlap_chars_used + previous_chars > overlap_limit:
                        break
                    overlap_batch.insert(0, previous_index)
                    overlap_chars_used += previous_chars
                batch = overlap_batch
                batch_chars = sum(_context_size_for_index(segments, overlap_index) for overlap_index in batch)
            else:
                batch = []
                batch_chars = 0
        if not batch or batch[-1] != index:
            batch.append(index)
            batch_chars += context_chars

    if batch:
        batches.append(batch)
    return batches


def _parse_llm_suggestions(parsed: dict, segments: list[TranscriptSegment]) -> list[CorrectionSuggestion]:
    rows = parsed.get("suggestions", [])
    if not isinstance(rows, list):
        raise ValueError("LLM JSON must contain a suggestions list.")
    by_id = {segment.segment_id: segment for segment in segments}
    suggestions: list[CorrectionSuggestion] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        segment_id = _coerce_segment_id(row)
        if segment_id is None:
            continue
        segment = by_id.get(segment_id)
        if not segment:
            continue
        suggested_text = _suggested_text_from_llm_row(row, segment)
        if not suggested_text or suggested_text == segment.text:
            continue
        confidence = _coerce_confidence(row.get("confidence"))
        suggestions.append(
            CorrectionSuggestion(
                segment_index=segment_id,
                start_seconds=segment.start_seconds,
                end_seconds=segment.end_seconds,
                original_text=segment.text,
                suggested_text=suggested_text,
                final_text=suggested_text,
                confidence=confidence,
                reason=str(row.get("reason") or "LLM context suggestion"),
                source="llm",
            )
        )
    logger.info("LLM correction returned %s usable suggestion(s)", len(suggestions))
    return suggestions


def _coerce_segment_id(row: dict) -> int | None:
    for key in ("segment_index", "segment_id", "index", "id"):
        raw_value = row.get(key)
        if raw_value is None:
            continue
        try:
            return int(raw_value)
        except (TypeError, ValueError):
            continue
    return None


def _suggested_text_from_llm_row(row: dict, segment: TranscriptSegment) -> str:
    for key in ("suggested_text", "corrected_text", "final_text"):
        value = str(row.get(key) or "").strip()
        if value:
            return normalize_digits(value)

    suspected_phrase = str(
        row.get("suspected_phrase")
        or row.get("wrong_phrase")
        or row.get("original_phrase")
        or ""
    ).strip()
    replacement_phrase = str(row.get("replacement_phrase") or row.get("correct_phrase") or row.get("replacement") or "").strip()
    if suspected_phrase and replacement_phrase and suspected_phrase in segment.text:
        return normalize_digits(segment.text.replace(suspected_phrase, replacement_phrase, 1))
    return normalize_digits(segment.text)


def _coerce_confidence(raw_value: object) -> float | None:
    if raw_value is None:
        return None
    try:
        return max(0.0, min(1.0, float(raw_value)))
    except (TypeError, ValueError):
        return None


def merge_suggestions(primary: list[CorrectionSuggestion], secondary: list[CorrectionSuggestion]) -> list[CorrectionSuggestion]:
    merged: dict[int, CorrectionSuggestion] = {suggestion.segment_index: suggestion for suggestion in primary}
    for suggestion in secondary:
        merged[suggestion.segment_index] = suggestion
    return list(merged.values())


def apply_suggestion(segment: TranscriptSegment, suggestion: CorrectionSuggestion, approved: bool = True) -> TranscriptSegment:
    return replace(
        segment,
        text=suggestion.final_text.strip() or suggestion.suggested_text,
        suggested_text=suggestion.suggested_text,
        corrected_text=suggestion.final_text.strip() or suggestion.suggested_text,
        correction_reason=suggestion.reason,
        confidence=suggestion.confidence if suggestion.confidence is not None else segment.confidence,
        is_user_approved=approved,
    )
