"""Application constants and defaults."""

from __future__ import annotations

from pathlib import Path

APP_TITLE = "Video Transcript Desktop App"
APP_VERSION = "1.0.0"

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}
VIDEO_FILE_DIALOG_FILTER = "Video files (*.mp4 *.mov *.mkv *.avi)"

MODEL_OPTIONS = ("tiny", "base", "small", "medium", "large-v3")
DEVICE_OPTIONS = ("auto", "cpu", "cuda")
LANGUAGE_OPTIONS = ("auto-detect", "thai", "english")

DEFAULT_MODEL = "medium"
DEFAULT_DEVICE = "auto"
DEFAULT_LANGUAGE = "auto-detect"
DEFAULT_VAD_FILTER = True
DEFAULT_AUDIO_NORMALIZE = True
DEFAULT_AUDIO_GAIN_DB = 0.0
DEFAULT_VAD_THRESHOLD = 0.35
DEFAULT_VAD_MIN_SILENCE_MS = 500
DEFAULT_RETRY_WITHOUT_VAD = True
DEFAULT_RETRY_MIN_SEGMENTS = 1
DEFAULT_OPEN_EXPORT_FOLDER = False
DEFAULT_KEEP_TEMP_AUDIO = False

SUBTITLE_MAX_CHARS_PER_LINE = 42
SUBTITLE_MAX_LINES = 2
SUBTITLE_MIN_DURATION_SECONDS = 0.80
SUBTITLE_MAX_DURATION_SECONDS = 7.00
SUBTITLE_GAP_SECONDS = 0.02

AUDIO_SAMPLE_RATE = 16000
WORKSPACE_ROOT_NAME = "video_transcript_desktop"

EXPORT_FORMATS = ("TXT", "SRT", "VTT", "CSV", "JSON")
EXPORT_EXTENSIONS = {
    "TXT": ".txt",
    "SRT": ".srt",
    "VTT": ".vtt",
    "CSV": ".csv",
    "JSON": ".json",
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
