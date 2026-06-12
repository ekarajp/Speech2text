"""faster-whisper transcription integration."""

from __future__ import annotations

import os
import site
import sys
from collections.abc import Callable
from dataclasses import replace
from math import isfinite
from pathlib import Path

from .config import SUBTITLE_MAX_CHARS_PER_LINE, SUBTITLE_MAX_DURATION_SECONDS, SUBTITLE_MAX_LINES
from .models import AppSettings, TranscriptSegment
from .subtitle_quality import clean_subtitle_text, normalize_subtitle_segments
from .utils import OperationCanceled, UserFacingError

ProgressCallback = Callable[[int, str], None]
CancelCheck = Callable[[], bool]
_CUDA_DLL_HANDLES: list[object] = []
_WHISPER_MODEL_CACHE: dict[tuple[str, str, str], object] = {}
LOW_VAD_COVERAGE_RATIO = 0.30
LARGE_VAD_GAP_SECONDS = 18.0
RETRY_TEXT_GAIN_RATIO = 1.10
RETRY_COVERAGE_GAIN_RATIO = 1.20
WORD_TIMESTAMP_MAX_CHARS = SUBTITLE_MAX_CHARS_PER_LINE * SUBTITLE_MAX_LINES
THAI_SENTENCE_MERGE_MAX_GAP_SECONDS = 2.50
THAI_SENTENCE_MERGE_STRONG_MAX_GAP_SECONDS = 3.50
THAI_SENTENCE_MERGE_MAX_DURATION_SECONDS = 8.5
THAI_SENTENCE_ENDINGS = (
    "ครับ",
    "ค่ะ",
    "คะ",
    "นะครับ",
    "นะคะ",
    "จ้ะ",
    "จ๊ะ",
    "ฮะ",
    "ไหม",
    "มั้ย",
    "หรือเปล่า",
    "แล้ว",
)
THAI_INCOMPLETE_ENDINGS = (
    "ที่",
    "ซึ่ง",
    "ว่า",
    "คือ",
    "เป็น",
    "มี",
    "ใน",
    "ของ",
    "กับ",
    "จาก",
    "โดย",
    "เพื่อ",
    "เพราะ",
    "และ",
    "หรือ",
    "แต่",
    "ถ้า",
    "จะ",
    "ได้",
    "ให้",
    "ต้อง",
    "เรียกว่า",
    "ระหว่าง",
)
THAI_STRONG_INCOMPLETE_ENDINGS = (
    "ที่",
    "ซึ่ง",
    "ว่า",
    "คือ",
    "ใน",
    "ของ",
    "กับ",
    "จาก",
    "โดย",
    "เพื่อ",
    "เพราะ",
    "และ",
    "หรือ",
    "แต่",
    "ถ้า",
    "ให้",
    "เรียกว่า",
    "ระหว่าง",
)
THAI_CONTINUATION_PREFIXES = (
    "ที่",
    "ซึ่ง",
    "ว่า",
    "ก็",
    "คือ",
    "เป็น",
    "ใน",
    "ของ",
    "กับ",
    "จาก",
    "โดย",
    "เพื่อ",
    "เพราะ",
    "และ",
    "หรือ",
    "แต่",
    "ถ้า",
    "การ",
    "สิ่ง",
)
THAI_NEW_SENTENCE_PREFIXES = (
    "ต่อมา",
    "ต่อไป",
    "ทีนี้",
    "ส่วน",
    "สำหรับ",
    "ในขณะเดียวกัน",
    "ดังนั้น",
    "เพราะฉะนั้น",
    "อย่างไรก็ตาม",
    "อีกเรื่อง",
    "อีกอย่าง",
    "นอกจากนี้",
)


class TranscriptionError(UserFacingError):
    """Raised when model loading or transcription fails."""


def _language_code(language: str) -> str | None:
    if language == "thai":
        return "th"
    if language == "english":
        return "en"
    return None


def _compute_type_for_device(device: str) -> str:
    if device == "cpu":
        return "int8"
    if device == "cuda":
        return "float16"
    return "int8"


def _runtime_device(device: str) -> str:
    """Map UI device choices to stable faster-whisper runtime devices."""
    if device == "cuda":
        return "cuda"
    return "cpu"


def _cuda_runtime_directories() -> list[Path]:
    """Return NVIDIA runtime DLL directories installed in this Python environment."""
    site_package_roots = {Path(sys.prefix) / "Lib" / "site-packages"}
    for package_root in site.getsitepackages():
        site_package_roots.add(Path(package_root))

    runtime_dirs: list[Path] = []
    for package_root in site_package_roots:
        nvidia_root = package_root / "nvidia"
        for relative_path in ("cublas/bin", "cudnn/bin", "cuda_nvrtc/bin"):
            runtime_dir = nvidia_root / relative_path
            if runtime_dir.exists():
                runtime_dirs.append(runtime_dir)
    return runtime_dirs


def configure_cuda_runtime_paths() -> list[Path]:
    """Make CUDA/cuDNN DLLs installed in the venv visible to Windows."""
    configured_dirs: list[Path] = []
    current_path = os.environ.get("PATH", "")

    for runtime_dir in _cuda_runtime_directories():
        runtime_dir_text = str(runtime_dir)
        if runtime_dir_text not in current_path:
            os.environ["PATH"] = runtime_dir_text + os.pathsep + os.environ.get("PATH", "")
            current_path = os.environ["PATH"]

        if hasattr(os, "add_dll_directory"):
            try:
                _CUDA_DLL_HANDLES.append(os.add_dll_directory(runtime_dir_text))
            except OSError:
                continue
        configured_dirs.append(runtime_dir)

    return configured_dirs


def _get_whisper_model(model_size: str, device: str, compute_type: str) -> object:
    """Load and keep Whisper models alive to avoid CUDA teardown crashes."""
    key = (model_size, device, compute_type)
    model = _WHISPER_MODEL_CACHE.get(key)
    if model is not None:
        return model

    from faster_whisper import WhisperModel

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    _WHISPER_MODEL_CACHE[key] = model
    return model


def _safe_seconds(value: object, fallback: float = 0.0) -> float:
    """Return a finite non-negative timestamp value."""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return fallback
    if not isfinite(seconds):
        return fallback
    return max(0.0, seconds)


def _build_segments(
    segments_iterable: object,
    duration: float,
    progress: ProgressCallback,
    check_canceled: Callable[[], None],
    progress_offset: int,
    progress_span: int,
    progress_label: str,
) -> list[TranscriptSegment]:
    """Normalize faster-whisper segments into app transcript segments."""
    segments: list[TranscriptSegment] = []

    for index, segment in enumerate(segments_iterable, start=1):
        check_canceled()
        segment_start = _safe_seconds(getattr(segment, "start", 0.0))
        segment_end = _safe_seconds(getattr(segment, "end", segment_start), fallback=segment_start)
        word_segments = _build_word_timed_segments(segment, len(segments) + 1)
        if word_segments:
            segments.extend(word_segments)
            end = word_segments[-1].end_seconds
        else:
            text = str(getattr(segment, "text", "")).strip()
            start = segment_start
            end = segment_end
            if text:
                segments.append(
                    TranscriptSegment(
                        segment_id=len(segments) + 1,
                        start_seconds=start,
                        end_seconds=max(start, end),
                        text=text,
                    )
                )

        if duration > 0:
            percent = progress_offset + min(progress_span, int((end / duration) * progress_span))
            progress(percent, f"{progress_label} segment {index}")

    return segments


def _build_word_timed_segments(segment: object, first_segment_id: int) -> list[TranscriptSegment]:
    words = _extract_timed_words(segment)
    if not words:
        return []

    segment_text = clean_subtitle_text(str(getattr(segment, "text", "")).strip())
    if segment_text and _has_thai_text(segment_text):
        return [
            TranscriptSegment(
                segment_id=first_segment_id,
                start_seconds=words[0][1],
                end_seconds=max(words[0][1], words[-1][2]),
                text=segment_text,
            )
        ]

    cues: list[TranscriptSegment] = []
    current_words: list[tuple[str, float, float]] = []
    current_chars = 0

    for word_text, word_start, word_end in words:
        extra_space = 1 if current_words and _needs_space_between(current_words[-1][0], word_text) else 0
        candidate_chars = current_chars + extra_space + len(word_text)
        cue_start = current_words[0][1] if current_words else word_start
        cue_duration = word_end - cue_start
        should_close = (
            bool(current_words)
            and (
                candidate_chars > WORD_TIMESTAMP_MAX_CHARS
                or cue_duration > SUBTITLE_MAX_DURATION_SECONDS
                or _ends_sentence(current_words[-1][0])
            )
        )
        if should_close:
            cues.append(_cue_from_words(first_segment_id + len(cues), current_words))
            current_words = []
            current_chars = 0
            extra_space = 0

        current_words.append((word_text, word_start, word_end))
        current_chars += extra_space + len(word_text)

    if current_words:
        cues.append(_cue_from_words(first_segment_id + len(cues), current_words))
    return cues


def _extract_timed_words(segment: object) -> list[tuple[str, float, float]]:
    timed_words: list[tuple[str, float, float]] = []
    for word in getattr(segment, "words", None) or []:
        text = clean_subtitle_text(str(getattr(word, "word", "")).strip())
        if not text:
            continue
        start = _optional_seconds(getattr(word, "start", None))
        end = _optional_seconds(getattr(word, "end", None))
        if start is None or end is None or end < start:
            continue
        timed_words.append((text, start, end))
    return timed_words


def _optional_seconds(value: object) -> float | None:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not isfinite(seconds) or seconds < 0.0:
        return None
    return seconds


def _cue_from_words(segment_id: int, words: list[tuple[str, float, float]]) -> TranscriptSegment:
    text = _join_timed_words(words)
    return TranscriptSegment(
        segment_id=segment_id,
        start_seconds=words[0][1],
        end_seconds=max(words[0][1], words[-1][2]),
        text=text,
    )


def _join_timed_words(words: list[tuple[str, float, float]]) -> str:
    text = ""
    for word_text, _, _ in words:
        if text and _needs_space_between(text[-1], word_text):
            text += " "
        text += word_text
    return clean_subtitle_text(text)


def _needs_space_between(left_text: str, right_text: str) -> bool:
    if not left_text or not right_text:
        return False
    if right_text[0] in ".,!?;:%)]}":
        return False
    if left_text[-1] in "([{":
        return False
    if _is_thai_char(left_text[-1]) and _is_thai_char(right_text[0]):
        return False
    return True


def _is_thai_char(character: str) -> bool:
    return "\u0e00" <= character <= "\u0e7f"


def _has_thai_text(text: str) -> bool:
    return any(_is_thai_char(character) for character in text)


def _ends_sentence(text: str) -> bool:
    return text.rstrip().endswith((".", "!", "?", "。", "！", "？"))


def _merge_thai_sentence_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    merged: list[TranscriptSegment] = []
    buffer: TranscriptSegment | None = None

    for segment in segments:
        text = clean_subtitle_text(segment.text)
        if not text:
            continue
        current = replace(segment, text=text)
        if buffer is None:
            buffer = current
            continue

        if _should_merge_thai_segments(buffer, current):
            buffer = _merge_two_segments(buffer, current)
        else:
            merged.append(buffer)
            buffer = current

    if buffer is not None:
        merged.append(buffer)

    return [
        replace(segment, segment_id=index)
        for index, segment in enumerate(merged, start=1)
    ]


def _should_merge_thai_segments(left: TranscriptSegment, right: TranscriptSegment) -> bool:
    left_text = clean_subtitle_text(left.text)
    right_text = clean_subtitle_text(right.text)
    if not _has_thai_text(left_text) and not _has_thai_text(right_text):
        return False
    gap = max(0.0, right.start_seconds - left.end_seconds)
    if right.end_seconds - left.start_seconds > THAI_SENTENCE_MERGE_MAX_DURATION_SECONDS:
        return False

    left_strongly_incomplete = _ends_with_thai_incomplete(left_text)
    if gap > THAI_SENTENCE_MERGE_MAX_GAP_SECONDS:
        return left_strongly_incomplete and gap <= THAI_SENTENCE_MERGE_STRONG_MAX_GAP_SECONDS

    if _starts_new_thai_sentence(right_text) and not left_strongly_incomplete:
        return False
    if left_strongly_incomplete:
        return True
    if _starts_with_thai_continuation(right_text) and not _ends_thai_sentence(left_text):
        return True
    return False


def _merge_two_segments(left: TranscriptSegment, right: TranscriptSegment) -> TranscriptSegment:
    separator = " " if _needs_space_between(left.text[-1:], right.text[:1]) else ""
    return replace(
        left,
        end_seconds=max(left.end_seconds, right.end_seconds),
        text=clean_subtitle_text(f"{left.text}{separator}{right.text}"),
    )


def _ends_with_thai_incomplete(text: str) -> bool:
    normalized = clean_subtitle_text(text).rstrip()
    return bool(normalized) and normalized.endswith(THAI_STRONG_INCOMPLETE_ENDINGS)


def _ends_thai_sentence(text: str) -> bool:
    normalized = clean_subtitle_text(text).rstrip()
    if not normalized:
        return False
    if normalized.endswith((".", "!", "?", "。", "！", "？")):
        return True
    if normalized.endswith(THAI_INCOMPLETE_ENDINGS):
        return False
    return normalized.endswith(THAI_SENTENCE_ENDINGS)


def _starts_with_thai_continuation(text: str) -> bool:
    normalized = clean_subtitle_text(text).lstrip()
    return normalized.startswith(THAI_CONTINUATION_PREFIXES)


def _starts_new_thai_sentence(text: str) -> bool:
    normalized = clean_subtitle_text(text).lstrip()
    return normalized.startswith(THAI_NEW_SENTENCE_PREFIXES)


def _vad_parameters(settings: AppSettings) -> dict[str, int | float]:
    """Build Silero VAD parameters accepted by faster-whisper."""
    threshold = min(0.95, max(0.05, float(settings.vad_threshold)))
    min_silence_ms = min(3000, max(100, int(settings.vad_min_silence_ms)))
    return {
        "threshold": threshold,
        "min_silence_duration_ms": min_silence_ms,
        "speech_pad_ms": 800,
    }


def _transcribed_duration(segments: list[TranscriptSegment]) -> float:
    """Return covered transcript duration with overlapping intervals counted once."""
    intervals = sorted(
        (segment.start_seconds, max(segment.start_seconds, segment.end_seconds))
        for segment in segments
        if segment.end_seconds > segment.start_seconds
    )
    if not intervals:
        return 0.0

    covered = 0.0
    current_start, current_end = intervals[0]
    for start, end in intervals[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
            continue
        covered += current_end - current_start
        current_start, current_end = start, end
    covered += current_end - current_start
    return covered


def _coverage_ratio(segments: list[TranscriptSegment], duration: float) -> float:
    if duration <= 0:
        return 0.0
    return min(1.0, _transcribed_duration(segments) / duration)


def _largest_gap_seconds(segments: list[TranscriptSegment], duration: float) -> float:
    if duration <= 0:
        return 0.0
    if not segments:
        return duration

    ordered = sorted(segments, key=lambda segment: segment.start_seconds)
    largest = max(0.0, ordered[0].start_seconds)
    previous_end = max(0.0, ordered[0].end_seconds)
    for segment in ordered[1:]:
        largest = max(largest, max(0.0, segment.start_seconds - previous_end))
        previous_end = max(previous_end, segment.end_seconds)
    return max(largest, max(0.0, duration - previous_end))


def _transcript_text_length(segments: list[TranscriptSegment]) -> int:
    return sum(len(segment.text.strip()) for segment in segments)


def _should_retry_without_vad(
    segments: list[TranscriptSegment],
    duration: float,
    settings: AppSettings,
) -> tuple[bool, str]:
    if len(segments) < max(1, settings.retry_min_segments):
        return True, f"only {len(segments)} segment(s) found"
    if duration <= 0:
        return False, ""

    coverage = _coverage_ratio(segments, duration)
    if coverage < LOW_VAD_COVERAGE_RATIO:
        return True, f"VAD covered only {coverage:.0%} of the audio"

    largest_gap = _largest_gap_seconds(segments, duration)
    if largest_gap >= LARGE_VAD_GAP_SECONDS:
        return True, f"VAD left a {largest_gap:.1f}s untranscribed gap"

    return False, ""


def _retry_result_is_better(
    original_segments: list[TranscriptSegment],
    retry_segments: list[TranscriptSegment],
    duration: float,
) -> bool:
    if len(retry_segments) > len(original_segments) and _transcript_text_length(retry_segments) >= _transcript_text_length(original_segments):
        return True

    original_text_length = _transcript_text_length(original_segments)
    retry_text_length = _transcript_text_length(retry_segments)
    if retry_text_length > max(original_text_length + 30, int(original_text_length * RETRY_TEXT_GAIN_RATIO)):
        return True

    if duration > 0:
        original_coverage = _coverage_ratio(original_segments, duration)
        retry_coverage = _coverage_ratio(retry_segments, duration)
        if retry_coverage > original_coverage * RETRY_COVERAGE_GAIN_RATIO and retry_text_length >= original_text_length:
            return True

    return False


def _transcribe_once(
    model: object,
    audio_path: Path,
    settings: AppSettings,
    vad_filter: bool,
    progress: ProgressCallback,
    check_canceled: Callable[[], None],
    progress_offset: int,
    progress_span: int,
    progress_label: str,
) -> tuple[list[TranscriptSegment], str | None, float]:
    """Run one faster-whisper pass and normalize segments."""
    check_canceled()
    transcribe_kwargs = {
        "language": _language_code(settings.language),
        "task": "transcribe",
        "vad_filter": vad_filter,
        "beam_size": 5,
        "word_timestamps": False,
        "condition_on_previous_text": False,
        "initial_prompt": settings.initial_prompt.strip() or None,
    }
    if vad_filter:
        transcribe_kwargs["vad_parameters"] = _vad_parameters(settings)

    segments_iterable, info = model.transcribe(str(audio_path), **transcribe_kwargs)
    detected_language = getattr(info, "language", None)
    duration = _safe_seconds(getattr(info, "duration", 0.0))
    segments = _build_segments(
        segments_iterable=segments_iterable,
        duration=duration,
        progress=progress,
        check_canceled=check_canceled,
        progress_offset=progress_offset,
        progress_span=progress_span,
        progress_label=progress_label,
    )
    return _merge_thai_sentence_segments(segments), detected_language, duration


def transcribe_audio(
    audio_path: Path,
    settings: AppSettings,
    progress_callback: ProgressCallback | None = None,
    cancel_check: CancelCheck | None = None,
) -> tuple[list[TranscriptSegment], str | None]:
    """Load faster-whisper and transcribe a WAV file into normalized segments."""
    if not audio_path.exists():
        raise TranscriptionError("The extracted audio file was not found.")

    if settings.device == "cuda":
        runtime_dirs = configure_cuda_runtime_paths()
        if not runtime_dirs:
            raise TranscriptionError(
                "CUDA was selected, but CUDA/cuDNN runtime DLLs were not found in this Python environment. "
                "Install the NVIDIA runtime packages with: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12"
            )

    try:
        import faster_whisper  # noqa: F401
    except ImportError as exc:
        raise TranscriptionError(
            "faster-whisper is not installed. Activate your virtual environment and run: pip install -r requirements.txt"
        ) from exc

    def progress(value: int, message: str) -> None:
        if progress_callback:
            progress_callback(value, message)

    def check_canceled() -> None:
        if cancel_check and cancel_check():
            raise OperationCanceled("Transcription was canceled.")

    try:
        check_canceled()
        progress(30, f"Loading Whisper model: {settings.model_size}")
        runtime_device = _runtime_device(settings.device)
        compute_type = _compute_type_for_device(settings.device)
        model = _get_whisper_model(settings.model_size, runtime_device, compute_type)

        check_canceled()
        progress(45, "Transcribing audio")
        segments, detected_language, duration = _transcribe_once(
            model=model,
            audio_path=audio_path,
            settings=settings,
            vad_filter=settings.vad_filter,
            progress=progress,
            check_canceled=check_canceled,
            progress_offset=45,
            progress_span=30,
            progress_label="Transcribing",
        )

        should_retry, retry_reason = _should_retry_without_vad(segments, duration, settings)
        if settings.vad_filter and settings.retry_without_vad and should_retry:
            progress(
                76,
                f"{retry_reason}. Retrying transcription without VAD filtering.",
            )
            retry_segments, retry_language, retry_duration = _transcribe_once(
                model=model,
                audio_path=audio_path,
                settings=settings,
                vad_filter=False,
                progress=progress,
                check_canceled=check_canceled,
                progress_offset=76,
                progress_span=4,
                progress_label="Retrying without VAD",
            )
            comparison_duration = retry_duration or duration
            if _retry_result_is_better(segments, retry_segments, comparison_duration):
                segments = retry_segments
                detected_language = retry_language or detected_language
                progress(80, "Using no-VAD retry result because it recovered more transcript text")
            else:
                progress(80, "Keeping VAD result because the no-VAD retry did not recover more text")

        progress(80, "Finalizing transcript")
        return normalize_subtitle_segments(segments), detected_language
    except OperationCanceled:
        raise
    except TranscriptionError:
        raise
    except Exception as exc:
        details = str(exc)
        if "cublas64_12" in details or "cudnn" in details.lower() or "cuda" in details.lower():
            raise TranscriptionError(
                "CUDA could not be loaded on this Windows system. Set Device to cpu, or install the matching "
                "NVIDIA CUDA/cuDNN runtime for your GPU before using cuda.\n\n"
                f"Details: {exc}"
            ) from exc
        raise TranscriptionError(
            "Transcription failed. Check the selected model, device, internet access for first model download, "
            "and CUDA availability if you selected cuda.\n\n"
            f"Details: {exc}"
        ) from exc
