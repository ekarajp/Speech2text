"""Small Windows executable launcher for local testing.

Build this file with PyInstaller and place the generated EXE beside the
``video_transcript_desktop`` folder. The EXE delegates to the project's virtual
environment so heavy packages and downloaded Whisper models stay outside the
launcher.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _launcher_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def main() -> int:
    root_dir = _launcher_dir()
    app_dir = root_dir / "video_transcript_desktop"
    app_main = app_dir / "main.py"
    app_python = app_dir / ".venv" / "Scripts" / "pythonw.exe"

    if not app_main.exists():
        raise FileNotFoundError(f"Application was not found: {app_main}")
    if not app_python.exists():
        app_python = app_dir / ".venv" / "Scripts" / "python.exe"
    if not app_python.exists():
        raise FileNotFoundError(f"Application virtual environment was not found: {app_python}")

    os.execv(str(app_python), [str(app_python), str(app_main), *sys.argv[1:]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
