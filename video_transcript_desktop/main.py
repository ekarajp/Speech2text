"""Application entry point for Video Transcript Desktop App."""

from __future__ import annotations

import os
import sys
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
APP_VENV_PYTHONW = APP_DIR / ".venv" / "Scripts" / "pythonw.exe"
APP_VENV_PYTHON = APP_DIR / ".venv" / "Scripts" / "python.exe"


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve().samefile(right.resolve())
    except OSError:
        return left.resolve() == right.resolve()


def _ensure_app_venv() -> None:
    current_python = Path(sys.executable)
    app_python = APP_VENV_PYTHONW if APP_VENV_PYTHONW.exists() else APP_VENV_PYTHON
    if app_python.exists() and not _same_path(current_python, app_python):
        os.execv(str(app_python), [str(app_python), str(Path(__file__).resolve()), *sys.argv[1:]])


def main() -> int:
    """Start the Qt application."""
    _ensure_app_venv()

    from PySide6.QtCore import QLocale
    from PySide6.QtWidgets import QApplication

    from src.app_window import MainWindow
    from src.config import APP_TITLE

    QLocale.setDefault(QLocale.c())

    app = QApplication(sys.argv)
    app.setApplicationName(APP_TITLE)

    window = MainWindow()
    window.show()

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
