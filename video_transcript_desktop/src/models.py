"""Typed data models used by the application."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from .config import (
    DEFAULT_DEVICE,
    DEFAULT_KEEP_TEMP_AUDIO,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEFAULT_OPEN_EXPORT_FOLDER,
    DEFAULT_AUDIO_GAIN_DB,
    DEFAULT_AUDIO_NORMALIZE,
    DEFAULT_RETRY_MIN_SEGMENTS,
    DEFAULT_RETRY_WITHOUT_VAD,
    DEFAULT_VAD_FILTER,
    DEFAULT_VAD_MIN_SILENCE_MS,
    DEFAULT_VAD_THRESHOLD,
)
from .text_utils import normalize_digits


@dataclass(frozen=True)
class TranscriptSegment:
    """A normalized transcript segment with second-based timestamps."""

    segment_id: int
    start_seconds: float
    end_seconds: float
    text: str
    translation_text: str = ""
    confidence: float | None = None
    suggested_text: str = ""
    corrected_text: str = ""
    correction_reason: str = ""
    is_locked: bool = False
    is_user_approved: bool = False

    def __post_init__(self) -> None:
        """Keep transcript text normalized for display and export."""
        object.__setattr__(self, "text", normalize_digits(self.text))
        object.__setattr__(self, "translation_text", normalize_digits(self.translation_text))

    def to_dict(self) -> dict[str, float | int | str]:
        """Return a JSON-serializable representation."""
        return asdict(self)


@dataclass(frozen=True)
class AppSettings:
    """User-selected transcription and export settings."""

    model_size: str = DEFAULT_MODEL
    device: str = DEFAULT_DEVICE
    language: str = DEFAULT_LANGUAGE
    vad_filter: bool = DEFAULT_VAD_FILTER
    vad_threshold: float = DEFAULT_VAD_THRESHOLD
    vad_min_silence_ms: int = DEFAULT_VAD_MIN_SILENCE_MS
    retry_without_vad: bool = DEFAULT_RETRY_WITHOUT_VAD
    retry_min_segments: int = DEFAULT_RETRY_MIN_SEGMENTS
    audio_normalize: bool = DEFAULT_AUDIO_NORMALIZE
    audio_gain_db: float = DEFAULT_AUDIO_GAIN_DB
    translation_mode: str = "none"
    initial_prompt: str = ""
    replacements_text: str = ""
    open_export_folder: bool = DEFAULT_OPEN_EXPORT_FOLDER
    keep_temp_audio: bool = DEFAULT_KEEP_TEMP_AUDIO


@dataclass(frozen=True)
class TranscriptionResult:
    """Completed transcription output and its processing metadata."""

    segments: list[TranscriptSegment]
    source_video: Path
    audio_path: Path | None
    workspace_dir: Path | None
    model_size: str
    detected_language: str | None
    elapsed_seconds: float
    translation_mode: str = "none"
    warning_message: str | None = None

    @property
    def segment_count(self) -> int:
        """Return the number of transcript segments."""
        return len(self.segments)
