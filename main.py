"""Launcher for the Video Transcript Desktop App.

This root-level file exists so PyCharm's default Run button starts the real
application even when the project root is opened one directory above the app.
It re-launches with the app's virtual environment when available, so installed
packages such as faster-whisper are resolved correctly.
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent
APP_DIR = ROOT_DIR / "video_transcript_desktop"
APP_MAIN = APP_DIR / "main.py"
APP_VENV_PYTHONW = APP_DIR / ".venv" / "Scripts" / "pythonw.exe"
APP_VENV_PYTHON = APP_DIR / ".venv" / "Scripts" / "python.exe"


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve().samefile(right.resolve())
    except OSError:
        return left.resolve() == right.resolve()


def main() -> int:
    """Run the real app with the correct project virtual environment."""
    if not APP_MAIN.exists():
        raise FileNotFoundError(f"Application entry point was not found: {APP_MAIN}")

    current_python = Path(sys.executable)
    app_python = APP_VENV_PYTHONW if APP_VENV_PYTHONW.exists() else APP_VENV_PYTHON
    if app_python.exists() and not _same_path(current_python, app_python):
        os.execv(str(app_python), [str(app_python), str(APP_MAIN), *sys.argv[1:]])

    sys.path.insert(0, str(APP_DIR))
    runpy.run_path(str(APP_MAIN), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
