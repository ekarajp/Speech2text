"""Text translation helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from .models import TranscriptSegment
from .text_utils import normalize_digits
from .utils import OperationCanceled, UserFacingError

ProgressCallback = Callable[[int, str], None]
CancelCheck = Callable[[], bool]

TRANSLATION_MODES = {
    "none": ("", ""),
    "th_to_en": ("th", "en"),
    "en_to_th": ("en", "th"),
}

TRANSLATION_TARGET_NAMES = {
    "th_to_en": "English",
    "en_to_th": "Thai",
}

TRANSLATION_TARGET_SUFFIXES = {
    "th_to_en": "en",
    "en_to_th": "th",
}


class TranslationError(UserFacingError):
    """Raised when text translation fails."""


def translation_target_name(translation_mode: str) -> str:
    """Return the user-facing target language name for a translation mode."""
    return TRANSLATION_TARGET_NAMES.get(translation_mode, "")


def translation_target_suffix(translation_mode: str) -> str:
    """Return a filename suffix for a translation mode target language."""
    return TRANSLATION_TARGET_SUFFIXES.get(translation_mode, "translated")


def translate_segments(
    segments: list[TranscriptSegment],
    translation_mode: str,
    progress_callback: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> list[TranscriptSegment]:
    """Translate segment text and attach the result to translation_text."""
    source_target = TRANSLATION_MODES.get(translation_mode)
    if not source_target or translation_mode == "none":
        return segments

    source_language, target_language = source_target

    try:
        from deep_translator import GoogleTranslator
    except ImportError as exc:
        raise TranslationError(
            "Translation support is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        translator = GoogleTranslator(source=source_language, target=target_language)
        translated_segments: list[TranscriptSegment] = []
        total = max(1, len(segments))

        for index, segment in enumerate(segments, start=1):
            if cancel_check and cancel_check():
                raise OperationCanceled("Translation was canceled.")

            translated_text = translator.translate(segment.text) if segment.text.strip() else ""
            translated_text = normalize_digits(translated_text or "")
            translated_segments.append(replace(segment, translation_text=translated_text or ""))

            if progress_callback:
                progress_callback(85 + min(10, int((index / total) * 10)), f"Translating segment {index}")

        return translated_segments
    except OperationCanceled:
        raise
    except Exception as exc:
        raise TranslationError(
            "Translation failed. Check your internet connection and try again. "
            "You can still export the original transcript.\n\n"
            f"Details: {exc}"
        ) from exc
