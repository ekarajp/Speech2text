"""ffmpeg integration helpers."""

from __future__ import annotations

import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from .config import AUDIO_SAMPLE_RATE
from .utils import OperationCanceled, UserFacingError

CancelCheck = Callable[[], bool]


class FFmpegError(UserFacingError):
    """Raised when ffmpeg is missing or audio extraction fails."""


def find_ffmpeg() -> str | None:
    """Return the ffmpeg executable path if it is available on PATH."""
    return shutil.which("ffmpeg")


def find_ffprobe() -> str | None:
    """Return the ffprobe executable path if it is available."""
    executable = shutil.which("ffprobe")
    if executable:
        return executable

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    sibling = Path(ffmpeg).with_name("ffprobe.exe")
    if sibling.exists():
        return str(sibling)
    return None


def ensure_ffmpeg_available() -> str:
    """Return ffmpeg executable path or raise a clear user-facing error."""
    executable = find_ffmpeg()
    if executable:
        return executable
    raise FFmpegError(
        "ffmpeg was not found. Install ffmpeg and add its bin folder to your Windows PATH, then restart PyCharm."
    )


def probe_media_duration_seconds(video_path: Path) -> float | None:
    """Return media duration in seconds, or None when ffprobe cannot read it."""
    ffprobe = find_ffprobe()
    if not ffprobe:
        return None

    command = [
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    try:
        completed = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=creationflags,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    try:
        duration = float(completed.stdout.strip())
    except ValueError:
        return None
    return duration if duration > 0 else None


def extract_audio_to_wav(
    video_path: Path,
    output_wav_path: Path,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    normalize_audio: bool = False,
    gain_db: float = 0.0,
    cancel_check: CancelCheck | None = None,
) -> Path:
    """Extract mono WAV audio suitable for Whisper transcription."""
    ffmpeg = ensure_ffmpeg_available()
    output_wav_path.parent.mkdir(parents=True, exist_ok=True)

    audio_filters: list[str] = []
    if normalize_audio:
        audio_filters.append("loudnorm=I=-16:TP=-1.5:LRA=11")
    if abs(gain_db) >= 0.1:
        audio_filters.append(f"volume={gain_db:.1f}dB")

    command = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-map",
        "0:a:0",
        "-vn",
    ]
    if audio_filters:
        command.extend(["-af", ",".join(audio_filters)])
    command.extend(
        [
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "wav",
            str(output_wav_path),
        ]
    )

    creationflags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=creationflags,
    )

    while True:
        if cancel_check and cancel_check():
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=2)
            raise OperationCanceled("Transcription was canceled while ffmpeg was extracting audio.")

        try:
            stdout, stderr = process.communicate(timeout=0.2)
            break
        except subprocess.TimeoutExpired:
            time.sleep(0.05)

    if process.returncode != 0:
        details = stderr.strip() or stdout.strip() or "No ffmpeg error details were returned."
        raise FFmpegError(
            "ffmpeg could not extract audio from the selected video. Make sure the file contains an audio track "
            "and is not corrupted.\n\n"
            f"Details: {details}"
        )

    if not output_wav_path.exists() or output_wav_path.stat().st_size == 0:
        raise FFmpegError("ffmpeg finished, but the extracted audio file is empty.")

    return output_wav_path
