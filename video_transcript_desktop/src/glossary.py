"""Editable glossary and custom dictionary support."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .llm_settings import user_data_dir
from .utils import UserFacingError


SCOPES = ("global", "project")


@dataclass(frozen=True)
class GlossaryEntry:
    wrong_form: str
    correct_form: str
    note: str = ""
    scope: str = "global"

    def normalized(self) -> "GlossaryEntry":
        scope = self.scope if self.scope in SCOPES else "global"
        return GlossaryEntry(
            wrong_form=self.wrong_form.strip(),
            correct_form=self.correct_form.strip(),
            note=self.note.strip(),
            scope=scope,
        )


class GlossaryManager:
    """Stores glossary entries in JSON and exposes import/export helpers."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (user_data_dir() / "glossary.json")

    def load(self) -> list[GlossaryEntry]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise UserFacingError(f"Could not load glossary.\n\nDetails: {exc}") from exc

        rows = raw.get("entries", raw) if isinstance(raw, dict) else raw
        if not isinstance(rows, list):
            return []

        entries: list[GlossaryEntry] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            entry = GlossaryEntry(
                wrong_form=str(row.get("wrong_form") or ""),
                correct_form=str(row.get("correct_form") or ""),
                note=str(row.get("note") or ""),
                scope=str(row.get("scope") or "global"),
            ).normalized()
            if entry.wrong_form and entry.correct_form:
                entries.append(entry)
        return entries

    def save(self, entries: list[GlossaryEntry]) -> None:
        clean_entries = [entry.normalized() for entry in entries if entry.wrong_form.strip() and entry.correct_form.strip()]
        payload = {"version": 1, "entries": [asdict(entry) for entry in clean_entries]}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            raise UserFacingError(f"Could not save glossary.\n\nDetails: {exc}") from exc

    def import_json(self, path: Path) -> list[GlossaryEntry]:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise UserFacingError(f"Could not import glossary JSON.\n\nDetails: {exc}") from exc
        rows = raw.get("entries", raw) if isinstance(raw, dict) else raw
        if not isinstance(rows, list):
            raise UserFacingError("Glossary JSON must contain a list or an object with an 'entries' list.")
        entries: list[GlossaryEntry] = []
        for row in rows:
            if isinstance(row, dict):
                entry = GlossaryEntry(
                    wrong_form=str(row.get("wrong_form") or ""),
                    correct_form=str(row.get("correct_form") or ""),
                    note=str(row.get("note") or ""),
                    scope=str(row.get("scope") or "global"),
                ).normalized()
                if entry.wrong_form and entry.correct_form:
                    entries.append(entry)
        return entries

    def export_json(self, entries: list[GlossaryEntry], path: Path) -> None:
        payload = {"version": 1, "entries": [asdict(entry.normalized()) for entry in entries]}
        try:
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            raise UserFacingError(f"Could not export glossary JSON.\n\nDetails: {exc}") from exc

