"""Filesystem and small utility helpers."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

from .config import SUPPORTED_VIDEO_EXTENSIONS, WORKSPACE_ROOT_NAME


class UserFacingError(RuntimeError):
    """Base exception for errors that can be shown directly to users."""


class OperationCanceled(UserFacingError):
    """Raised when the user cancels a running operation."""


def create_workspace() -> Path:
    """Create a unique temporary workspace for one transcription job."""
    root = Path(tempfile.gettempdir()) / WORKSPACE_ROOT_NAME / "jobs"
    workspace = root / uuid.uuid4().hex
    workspace.mkdir(parents=True, exist_ok=False)
    return workspace


def validate_video_file(path: Path | None) -> None:
    """Validate that a selected path points to a supported video file."""
    if not path:
        raise UserFacingError("No video file was selected.")
    if not path.exists() or not path.is_file():
        raise UserFacingError("The selected video file does not exist.")
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_VIDEO_EXTENSIONS))
        raise UserFacingError(f"Unsupported file type. Supported formats: {supported}.")


def safe_copy_video(source: Path, workspace: Path) -> Path:
    """Copy a video file into the temporary workspace."""
    validate_video_file(source)
    workspace.mkdir(parents=True, exist_ok=True)
    destination = workspace / source.name
    if destination.exists():
        destination = workspace / f"{source.stem}_{uuid.uuid4().hex[:8]}{source.suffix}"
    try:
        shutil.copy2(source, destination)
    except OSError as exc:
        raise UserFacingError(f"Could not copy the selected video into the temporary workspace.\n\nDetails: {exc}") from exc
    return destination


def preserve_audio_file(audio_path: Path | None) -> Path | None:
    """Copy an extracted audio file into a preserved temp location."""
    if audio_path is None or not audio_path.exists():
        return None

    preserved_root = Path(tempfile.gettempdir()) / WORKSPACE_ROOT_NAME / "preserved_audio"
    preserved_root.mkdir(parents=True, exist_ok=True)
    preserved_path = preserved_root / audio_path.name
    if preserved_path.exists():
        preserved_path = preserved_root / f"{audio_path.stem}_{uuid.uuid4().hex[:8]}{audio_path.suffix}"

    try:
        shutil.copy2(audio_path, preserved_path)
    except OSError as exc:
        raise UserFacingError(f"Could not preserve the temporary audio file.\n\nDetails: {exc}") from exc
    return preserved_path


def cleanup_workspace(workspace: Path | None, keep_audio_path: Path | None = None) -> None:
    """Remove a temporary workspace, optionally preserving one audio file."""
    if workspace is None or not workspace.exists():
        return

    if keep_audio_path:
        preserve_audio_file(keep_audio_path)

    shutil.rmtree(workspace, ignore_errors=True)


def cleanup_empty_temp_roots() -> None:
    """Remove empty app temp folders left after job cleanup."""
    root = Path(tempfile.gettempdir()) / WORKSPACE_ROOT_NAME
    jobs_root = root / "jobs"
    for folder in (jobs_root, root):
        try:
            folder.rmdir()
        except OSError:
            pass


def default_export_stem(video_path: Path | None) -> str:
    """Return a practical export file stem for the current video."""
    if video_path:
        return f"{video_path.stem}_transcript"
    return "transcript"


def open_folder(path: Path) -> None:
    """Open a folder in Windows Explorer."""
    folder = path if path.is_dir() else path.parent
    if not folder.exists():
        raise UserFacingError("The export folder does not exist.")
    creationflags = subprocess.CREATE_NO_WINDOW if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
    try:
        subprocess.Popen(["explorer.exe", str(folder)], creationflags=creationflags)
    except OSError as exc:
        raise UserFacingError(f"Could not open the export folder.\n\nDetails: {exc}") from exc


def format_elapsed(seconds: float) -> str:
    """Format elapsed processing time for status messages."""
    minutes, secs = divmod(int(round(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"
