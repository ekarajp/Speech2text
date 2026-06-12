"""Main PySide6 window and worker-thread integration."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QLocale, QObject, Qt, QThread, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QInputDialog,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .correction import (
    CORRECTION_MODES,
    LLMOutputFormatError,
    TOPICS,
    CorrectionOptions,
    CorrectionSuggestion,
    apply_suggestion,
    build_llm_suggestions,
    build_rule_based_suggestions,
    is_suspicious_segment,
    merge_suggestions,
)
from .config import (
    APP_TITLE,
    APP_VERSION,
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
    DEVICE_OPTIONS,
    EXPORT_EXTENSIONS,
    EXPORT_FORMATS,
    LANGUAGE_OPTIONS,
    MODEL_OPTIONS,
    VIDEO_FILE_DIALOG_FILTER,
)
from .exporters import export_transcript
from .ffmpeg_utils import extract_audio_to_wav, probe_media_duration_seconds
from .formatters import preview_text, table_row
from .glossary import GlossaryEntry, GlossaryManager, SCOPES
from .llm_providers import create_provider
from .llm_providers import LLMRequestTimeoutError
from .llm_settings import (
    DEFAULT_BASE_URLS,
    DEFAULT_MODELS,
    LLM_CONTEXT_MAX_CHARS_LIMIT,
    LLM_MAX_OUTPUT_TOKENS_LIMIT,
    LLMSettings,
    LLMSettingsManager,
    PROVIDERS,
)
from .models import AppSettings, TranscriptionResult, TranscriptSegment
from .postprocessing import apply_replacements, parse_replacements
from .subtitle_quality import clamp_segments_to_duration
from .transcription import transcribe_audio
from .translation import translate_segments, translation_target_name, translation_target_suffix
from .utils import (
    OperationCanceled,
    UserFacingError,
    cleanup_empty_temp_roots,
    cleanup_workspace,
    create_workspace,
    default_export_stem,
    format_elapsed,
    open_folder,
    preserve_audio_file,
    safe_copy_video,
    validate_video_file,
)


ASCII_NUMBER_LOCALE = QLocale.c()


class LLMSettingsDialog(QDialog):
    """Small settings dialog for provider API configuration."""

    connection_state_changed = Signal(str, str)

    def __init__(self, settings: LLMSettings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("LLM Provider Settings")
        self.settings = settings
        self.connection_state = "disabled"
        self.connection_detail = "Disconnected. LLM is not connected."
        self._build_ui()
        self._load_settings(settings)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.enabled_checkbox = QCheckBox("Enable LLM features")
        self.provider_combo = QComboBox()
        self.provider_combo.addItems(PROVIDERS)
        self.model_edit = QLineEdit()
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.Password)
        self.base_url_edit = QLineEdit()
        self.timeout_spin = QSpinBox()
        self.timeout_spin.setRange(1, 3600)
        self.timeout_spin.setSuffix(" s")
        self.timeout_spin.setLocale(ASCII_NUMBER_LOCALE)
        self.temperature_spin = QDoubleSpinBox()
        self.temperature_spin.setRange(0.0, 2.0)
        self.temperature_spin.setSingleStep(0.1)
        self.temperature_spin.setDecimals(2)
        self.temperature_spin.setLocale(ASCII_NUMBER_LOCALE)
        self.max_tokens_spin = QSpinBox()
        self.max_tokens_spin.setRange(1, LLM_MAX_OUTPUT_TOKENS_LIMIT)
        self.max_tokens_spin.setLocale(ASCII_NUMBER_LOCALE)
        self.context_window_max_spin = QSpinBox()
        self.context_window_max_spin.setRange(1000, LLM_CONTEXT_MAX_CHARS_LIMIT)
        self.context_window_max_spin.setSingleStep(1000)
        self.context_window_max_spin.setSuffix(" chars")
        self.context_window_max_spin.setLocale(ASCII_NUMBER_LOCALE)
        self.context_window_max_spin.setToolTip("Approximate maximum context size sent to the LLM per batch.")
        self.context_window_min_spin = QSpinBox()
        self.context_window_min_spin.setRange(1000, LLM_CONTEXT_MAX_CHARS_LIMIT)
        self.context_window_min_spin.setSingleStep(1000)
        self.context_window_min_spin.setSuffix(" chars")
        self.context_window_min_spin.setLocale(ASCII_NUMBER_LOCALE)
        self.context_window_min_spin.setToolTip("Smallest batch size the app will fall back to automatically after timeouts.")
        self.context_window_overlap_spin = QSpinBox()
        self.context_window_overlap_spin.setRange(0, LLM_CONTEXT_MAX_CHARS_LIMIT)
        self.context_window_overlap_spin.setSingleStep(500)
        self.context_window_overlap_spin.setSuffix(" chars")
        self.context_window_overlap_spin.setLocale(ASCII_NUMBER_LOCALE)
        self.context_window_overlap_spin.setToolTip("Approximate overlap carried from one batch into the next to keep context continuity.")
        self.streaming_checkbox = QCheckBox("Use streaming if supported")
        self.streaming_checkbox.setEnabled(False)
        self.connection_dot = QLabel()
        self.connection_dot.setFixedSize(12, 12)
        self.connection_label = QLabel()
        self.connection_label.setWordWrap(True)
        connection_row = QWidget()
        connection_layout = QHBoxLayout(connection_row)
        connection_layout.setContentsMargins(0, 0, 0, 0)
        connection_layout.setSpacing(8)
        connection_layout.addWidget(self.connection_dot, 0, Qt.AlignTop)
        connection_layout.addWidget(self.connection_label, 1)

        form.addRow("", self.enabled_checkbox)
        form.addRow("Provider", self.provider_combo)
        form.addRow("Model name", self.model_edit)
        form.addRow("API key", self.api_key_edit)
        form.addRow("Base URL / Endpoint", self.base_url_edit)
        form.addRow("Timeout", self.timeout_spin)
        form.addRow("Temperature", self.temperature_spin)
        form.addRow("Max tokens", self.max_tokens_spin)
        form.addRow("Context max", self.context_window_max_spin)
        form.addRow("Context min", self.context_window_min_spin)
        form.addRow("Overlap", self.context_window_overlap_spin)
        form.addRow("", self.streaming_checkbox)
        form.addRow("Connection", connection_row)
        layout.addLayout(form)

        button_row = QHBoxLayout()
        self.connect_button = QPushButton("Connect")
        self.disconnect_button = QPushButton("Disconnect")
        button_row.addWidget(self.connect_button)
        button_row.addWidget(self.disconnect_button)
        layout.addLayout(button_row)
        self.button_box = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        layout.addWidget(self.button_box)

        self.provider_combo.currentTextChanged.connect(self._provider_changed)
        self.model_edit.textChanged.connect(self._mark_connection_dirty)
        self.api_key_edit.textChanged.connect(self._mark_connection_dirty)
        self.base_url_edit.textChanged.connect(self._mark_connection_dirty)
        self.timeout_spin.valueChanged.connect(self._mark_connection_dirty)
        self.context_window_max_spin.valueChanged.connect(self._normalize_context_window_controls)
        self.context_window_min_spin.valueChanged.connect(self._normalize_context_window_controls)
        self.context_window_overlap_spin.valueChanged.connect(self._normalize_context_window_controls)
        self.connect_button.clicked.connect(self._connect_provider)
        self.disconnect_button.clicked.connect(self._disconnect_provider)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)

    def _load_settings(self, settings: LLMSettings) -> None:
        self.enabled_checkbox.setChecked(settings.enabled)
        self.provider_combo.setCurrentText(settings.normalized_provider())
        self.model_edit.setText(settings.model_name)
        self.api_key_edit.setText(settings.api_key)
        self.base_url_edit.setText(settings.base_url)
        self.timeout_spin.setValue(settings.timeout_seconds)
        self.temperature_spin.setValue(settings.temperature)
        self.max_tokens_spin.setValue(settings.max_tokens)
        self.context_window_max_spin.setValue(settings.context_window_max_chars)
        self.context_window_min_spin.setValue(settings.context_window_min_chars)
        self.context_window_overlap_spin.setValue(settings.context_window_overlap_chars)
        self.streaming_checkbox.setChecked(settings.use_streaming)
        self._normalize_context_window_controls()
        self._provider_changed(settings.normalized_provider())
        if settings.enabled:
            self._update_connection_state("unknown", "Configured. Click Connect to verify and enable it.")
        else:
            self._update_connection_state("disabled", "Disconnected. LLM is not connected.")

    def _provider_changed(self, provider: str) -> None:
        if not self.model_edit.text().strip() or self.model_edit.text().strip() in DEFAULT_MODELS.values():
            self.model_edit.setText(DEFAULT_MODELS.get(provider, ""))
        if not self.base_url_edit.text().strip() or self.base_url_edit.text().strip() in DEFAULT_BASE_URLS.values():
            self.base_url_edit.setText(DEFAULT_BASE_URLS.get(provider, ""))
        self._mark_connection_dirty()

    def _mark_connection_dirty(self) -> None:
        if self.connection_state == "checking":
            return
        detail = "Configuration changed. Click Connect to verify this provider."
        if self.enabled_checkbox.isChecked():
            self._update_connection_state("unknown", detail)
        else:
            self._update_connection_state("disabled", "Disconnected. LLM is not connected.")

    def _normalize_context_window_controls(self) -> None:
        max_value = self.context_window_max_spin.value()
        min_value = min(self.context_window_min_spin.value(), max_value)
        overlap_limit = max(0, min_value - 1000)
        overlap_value = min(self.context_window_overlap_spin.value(), overlap_limit)

        self.context_window_min_spin.blockSignals(True)
        self.context_window_overlap_spin.blockSignals(True)
        self.context_window_min_spin.setValue(min_value)
        self.context_window_overlap_spin.setMaximum(overlap_limit)
        self.context_window_overlap_spin.setValue(overlap_value)
        self.context_window_min_spin.blockSignals(False)
        self.context_window_overlap_spin.blockSignals(False)
        self._mark_connection_dirty()

    def current_settings(self) -> LLMSettings:
        return LLMSettings(
            enabled=self.enabled_checkbox.isChecked(),
            provider=self.provider_combo.currentText(),
            model_name=self.model_edit.text().strip(),
            api_key=self.api_key_edit.text().strip(),
            base_url=self.base_url_edit.text().strip(),
            timeout_seconds=self.timeout_spin.value(),
            temperature=self.temperature_spin.value(),
            max_tokens=self.max_tokens_spin.value(),
            context_window_max_chars=self.context_window_max_spin.value(),
            context_window_min_chars=self.context_window_min_spin.value(),
            context_window_overlap_chars=self.context_window_overlap_spin.value(),
            use_streaming=self.streaming_checkbox.isChecked(),
        )

    def _update_connection_state(self, state: str, detail: str, emit_signal: bool = False) -> None:
        palette = {
            "disabled": ("#9ca3af", "Disconnected"),
            "unknown": ("#6b7280", "Not checked"),
            "checking": ("#f59e0b", "Connecting"),
            "online": ("#16a34a", "Connected and ready"),
            "offline": ("#dc2626", "Connect failed"),
        }
        color, label = palette.get(state, palette["unknown"])
        self.connection_state = state
        self.connection_detail = detail
        self.connection_dot.setStyleSheet(
            f"background-color: {color}; border-radius: 6px; min-width: 12px; min-height: 12px;"
        )
        self.connection_label.setText(label)
        self.connection_label.setToolTip(detail)
        self.connection_dot.setToolTip(detail)
        self.disconnect_button.setEnabled(self.enabled_checkbox.isChecked() or state in {"online", "offline", "checking"})
        if emit_signal:
            self.connection_state_changed.emit(state, detail)

    def _connect_provider(self) -> None:
        self._update_connection_state("checking", "Connecting to the configured LLM provider...", emit_signal=True)
        QApplication.processEvents()
        try:
            provider = create_provider(self.current_settings())
            message = provider.test_connection()
            self.enabled_checkbox.setChecked(True)
            detail = f"Connected. Ready to use. {message}"
            self._update_connection_state("online", detail, emit_signal=True)
            QMessageBox.information(self, "Connected", detail)
        except UserFacingError as exc:
            self.enabled_checkbox.setChecked(False)
            self._update_connection_state("offline", str(exc), emit_signal=True)
            QMessageBox.critical(self, "Connect Failed", str(exc))

    def _disconnect_provider(self) -> None:
        self.enabled_checkbox.setChecked(False)
        self._update_connection_state("disabled", "Disconnected. LLM is not connected.", emit_signal=True)


class GlossaryDialog(QDialog):
    """JSON-backed glossary editor."""

    def __init__(self, entries: list[GlossaryEntry], manager: GlossaryManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Glossary Manager")
        self.entries = list(entries)
        self.manager = manager
        self._build_ui()
        self._populate()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["wrong_form", "correct_form", "note", "scope"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        layout.addWidget(self.table)

        row = QHBoxLayout()
        self.add_button = QPushButton("Add")
        self.delete_button = QPushButton("Delete Selected")
        self.import_button = QPushButton("Import JSON")
        self.export_button = QPushButton("Export JSON")
        row.addWidget(self.add_button)
        row.addWidget(self.delete_button)
        row.addWidget(self.import_button)
        row.addWidget(self.export_button)
        layout.addLayout(row)

        self.button_box = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        layout.addWidget(self.button_box)
        self.add_button.clicked.connect(self._add_row)
        self.delete_button.clicked.connect(self._delete_selected)
        self.import_button.clicked.connect(self._import_json)
        self.export_button.clicked.connect(self._export_json)
        self.button_box.accepted.connect(self.accept)
        self.button_box.rejected.connect(self.reject)

    def _populate(self) -> None:
        self.table.setRowCount(0)
        for entry in self.entries:
            self._add_row(entry)

    def _add_row(self, entry: GlossaryEntry | None = None) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        entry = entry or GlossaryEntry("", "", "", "global")
        for column, value in enumerate((entry.wrong_form, entry.correct_form, entry.note, entry.scope)):
            item = QTableWidgetItem(value)
            self.table.setItem(row, column, item)

    def _delete_selected(self) -> None:
        rows = sorted({item.row() for item in self.table.selectedItems()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)

    def current_entries(self) -> list[GlossaryEntry]:
        entries: list[GlossaryEntry] = []
        for row in range(self.table.rowCount()):
            values = [self.table.item(row, column).text().strip() if self.table.item(row, column) else "" for column in range(4)]
            scope = values[3] if values[3] in SCOPES else "global"
            entry = GlossaryEntry(values[0], values[1], values[2], scope).normalized()
            if entry.wrong_form and entry.correct_form:
                entries.append(entry)
        return entries

    def _import_json(self) -> None:
        file_name, _ = QFileDialog.getOpenFileName(self, "Import Glossary JSON", str(Path.home()), "JSON files (*.json)")
        if not file_name:
            return
        try:
            self.entries = self.manager.import_json(Path(file_name))
            self._populate()
        except UserFacingError as exc:
            QMessageBox.critical(self, "Import Failed", str(exc))

    def _export_json(self) -> None:
        file_name, _ = QFileDialog.getSaveFileName(self, "Export Glossary JSON", str(Path.home() / "glossary.json"), "JSON files (*.json)")
        if not file_name:
            return
        path = Path(file_name)
        if path.suffix.lower() != ".json":
            path = path.with_suffix(".json")
        try:
            self.manager.export_json(self.current_entries(), path)
            QMessageBox.information(self, "Export Complete", f"Glossary exported:\n{path}")
        except UserFacingError as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))


class TranscriptionWorker(QObject):
    """Run video preparation and transcription away from the GUI thread."""

    progress_changed = Signal(int, str)
    finished = Signal(object)
    failed = Signal(str)
    canceled = Signal(str)

    def __init__(self, video_path: Path, settings: AppSettings) -> None:
        super().__init__()
        self.video_path = video_path
        self.settings = settings
        self._cancel_requested = False

    @Slot()
    def request_cancel(self) -> None:
        """Ask the worker to stop at the next safe checkpoint."""
        self._cancel_requested = True

    def _check_canceled(self) -> bool:
        return self._cancel_requested

    @Slot()
    def run(self) -> None:
        """Execute the complete transcription pipeline."""
        workspace: Path | None = None
        audio_path: Path | None = None
        preserved_audio_path: Path | None = None
        warning_message: str | None = None
        started = time.perf_counter()

        try:
            self.progress_changed.emit(5, "Preparing temporary workspace")
            validate_video_file(self.video_path)
            if self._check_canceled():
                raise OperationCanceled("Transcription was canceled before processing started.")
            workspace = create_workspace()

            self.progress_changed.emit(12, "Copying video to temporary workspace")
            imported_video = safe_copy_video(self.video_path, workspace)
            media_duration_seconds = probe_media_duration_seconds(imported_video)
            if self._check_canceled():
                raise OperationCanceled("Transcription was canceled before audio extraction.")

            self.progress_changed.emit(20, "Extracting audio with ffmpeg")
            audio_path = workspace / f"{imported_video.stem}_mono_16k.wav"
            extract_audio_to_wav(
                imported_video,
                audio_path,
                normalize_audio=self.settings.audio_normalize,
                gain_db=self.settings.audio_gain_db,
                cancel_check=self._check_canceled,
            )

            segments, detected_language = transcribe_audio(
                audio_path,
                self.settings,
                progress_callback=lambda value, message: self.progress_changed.emit(value, message),
                cancel_check=self._check_canceled,
            )
            segments = clamp_segments_to_duration(segments, media_duration_seconds)

            if self._check_canceled():
                raise OperationCanceled("Transcription was canceled before finalizing results.")

            replacements = parse_replacements(self.settings.replacements_text)
            if replacements:
                self.progress_changed.emit(82, f"Applying {len(replacements)} replacement rule(s)")
                segments = apply_replacements(segments, replacements)

            if self.settings.translation_mode != "none":
                self.progress_changed.emit(85, "Translating transcript")
                segments = translate_segments(
                    segments,
                    self.settings.translation_mode,
                    progress_callback=lambda value, message: self.progress_changed.emit(value, message),
                    cancel_check=self._check_canceled,
                )

            if self.settings.keep_temp_audio:
                self.progress_changed.emit(98, "Preserving temporary audio file")
                try:
                    preserved_audio_path = preserve_audio_file(audio_path)
                except UserFacingError as exc:
                    warning_message = str(exc)

            cleanup_workspace(workspace)
            cleanup_empty_temp_roots()
            workspace = None

            elapsed = time.perf_counter() - started
            self.progress_changed.emit(100, "Transcription complete")
            self.finished.emit(
                TranscriptionResult(
                    segments=segments,
                    source_video=self.video_path,
                    audio_path=preserved_audio_path,
                    workspace_dir=None,
                    model_size=self.settings.model_size,
                    detected_language=detected_language,
                    elapsed_seconds=elapsed,
                    translation_mode=self.settings.translation_mode,
                    warning_message=warning_message,
                )
            )
        except OperationCanceled as exc:
            if workspace is not None:
                cleanup_workspace(workspace)
                cleanup_empty_temp_roots()
            self.canceled.emit(str(exc))
        except UserFacingError as exc:
            if workspace is not None:
                try:
                    cleanup_workspace(workspace, audio_path if self.settings.keep_temp_audio else None)
                    cleanup_empty_temp_roots()
                except UserFacingError:
                    cleanup_workspace(workspace)
            self.failed.emit(str(exc))
        except Exception as exc:
            if workspace is not None:
                try:
                    cleanup_workspace(workspace, audio_path if self.settings.keep_temp_audio else None)
                    cleanup_empty_temp_roots()
                except UserFacingError:
                    cleanup_workspace(workspace)
            self.failed.emit(f"An unexpected error occurred.\n\nDetails: {exc}")


class CorrectionWorker(QObject):
    """Run rule and LLM correction checks away from the GUI thread."""

    progress_changed = Signal(str)
    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        segments: list[TranscriptSegment],
        glossary_entries: list[GlossaryEntry],
        options: CorrectionOptions,
        llm_settings: LLMSettings,
        auto_trigger: bool,
    ) -> None:
        super().__init__()
        self.segments = list(segments)
        self.glossary_entries = list(glossary_entries)
        self.options = options
        self.llm_settings = llm_settings
        self.auto_trigger = auto_trigger

    @Slot()
    def run(self) -> None:
        try:
            self.progress_changed.emit("Checking transcript with local rules")
            rule_suggestions = build_rule_based_suggestions(self.segments, self.glossary_entries, self.options)
            suggestions = rule_suggestions
            llm_error: str | None = None
            llm_error_detail: str | None = None
            llm_suggestion_count = 0
            reviewed_count = 0
            llm_status_state = "disabled"
            llm_status_detail = "LLM correction was not requested."
            llm_disabled = False

            if self.options.use_llm:
                if not self.llm_settings.enabled:
                    llm_disabled = True
                    llm_status_state = "disabled"
                    llm_status_detail = "LLM correction skipped because LLM features are disabled."
                    self.progress_changed.emit(llm_status_detail)
                else:
                    try:
                        self.progress_changed.emit("Sending correction request to LLM")
                        provider = create_provider(self.llm_settings)
                        reviewed_count = sum(
                            1 for segment in self.segments if not segment.is_locked and segment.text.strip()
                        )
                        llm_suggestions = build_llm_suggestions(
                            self.segments,
                            self.glossary_entries,
                            self.options,
                            provider,
                        )
                        llm_suggestion_count = len(llm_suggestions)
                        suggestions = merge_suggestions(rule_suggestions, llm_suggestions)
                        llm_status_state = "online"
                        llm_status_detail = f"Online. Last check found {llm_suggestion_count} LLM suggestion(s)."
                    except LLMRequestTimeoutError as exc:
                        llm_error = "LLM correction request timed out."
                        llm_error_detail = str(exc)
                        llm_status_state = "online"
                        llm_status_detail = "Connected, but the last correction request timed out."
                    except LLMOutputFormatError as exc:
                        llm_error = "LLM returned a response that could not be parsed."
                        llm_error_detail = str(exc)
                        llm_status_state = "online"
                        llm_status_detail = "Connected, but the last correction response was not valid JSON."
                    except UserFacingError as exc:
                        llm_error = "LLM correction failed."
                        llm_error_detail = str(exc)
                        llm_status_state = "offline"
                        llm_status_detail = str(exc)

            self.finished.emit(
                {
                    "suggestions": suggestions,
                    "rule_count": len(rule_suggestions),
                    "llm_count": llm_suggestion_count,
                    "reviewed_count": reviewed_count,
                    "llm_error": llm_error,
                    "llm_error_detail": llm_error_detail,
                    "llm_status_state": llm_status_state,
                    "llm_status_detail": llm_status_detail,
                    "llm_disabled": llm_disabled,
                    "auto_trigger": self.auto_trigger,
                    "mode": self.options.mode,
                    "used_llm": self.options.use_llm,
                }
            )
        except Exception as exc:
            self.failed.emit(f"Correction check failed.\n\nDetails: {exc}")


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self) -> None:
        super().__init__()
        self.selected_video_path: Path | None = None
        self.result: TranscriptionResult | None = None
        self.thread: QThread | None = None
        self.worker: TranscriptionWorker | None = None
        self.correction_thread: QThread | None = None
        self.correction_worker: CorrectionWorker | None = None
        self._updating_table = False
        self.correction_suggestions: list[CorrectionSuggestion] = []
        self.llm_status_state = "disabled"
        self.llm_status_detail = "LLM features are disabled."
        self.llm_settings_manager = LLMSettingsManager()
        self.glossary_manager = GlossaryManager()
        try:
            self.llm_settings = self.llm_settings_manager.load()
            self.glossary_entries = self.glossary_manager.load()
        except UserFacingError as exc:
            self.llm_settings = LLMSettings()
            self.glossary_entries: list[GlossaryEntry] = []
            QMessageBox.warning(self, "Settings Load Warning", str(exc))

        self.setWindowTitle(f"{APP_TITLE} {APP_VERSION}")
        self.resize(1200, 760)

        self._build_ui()
        self._connect_signals()
        self._set_export_buttons_enabled(False)
        self._set_processing_state(False)
        self._refresh_llm_status_from_settings()
        self._set_status("Ready")

    def _build_ui(self) -> None:
        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 6)
        root_layout.setSpacing(8)

        top_row = QHBoxLayout()
        self.open_button = QPushButton("Open Video")
        self.start_button = QPushButton("Start Transcription")
        self.cancel_button = QPushButton("Cancel")
        self.clear_button = QPushButton("Clear")
        self.selected_file_label = QLabel("No video selected")
        self.selected_file_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.selected_file_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        top_row.addWidget(self.open_button)
        top_row.addWidget(self.start_button)
        top_row.addWidget(self.cancel_button)
        top_row.addWidget(self.clear_button)
        top_row.addWidget(self.selected_file_label, stretch=1)
        root_layout.addLayout(top_row)

        main_splitter = QSplitter(Qt.Horizontal)
        main_splitter.addWidget(self._build_settings_panel())
        main_splitter.addWidget(self._build_transcript_panel())
        main_splitter.setStretchFactor(0, 0)
        main_splitter.setStretchFactor(1, 1)
        root_layout.addWidget(main_splitter, stretch=1)

        self.setCentralWidget(central)

        status_bar = QStatusBar(self)
        self.status_label = QLabel("Ready")
        self.progress_bar = QProgressBar()
        self.progress_bar.setLocale(ASCII_NUMBER_LOCALE)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedWidth(260)
        status_bar.addWidget(self.status_label, stretch=1)
        status_bar.addPermanentWidget(self.progress_bar)
        self.setStatusBar(status_bar)

    def _build_settings_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMinimumWidth(260)
        panel.setMaximumWidth(340)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 8, 0)
        layout.setSpacing(10)

        settings_group = QGroupBox("Options")
        form = QFormLayout(settings_group)

        self.model_combo = QComboBox()
        self.model_combo.addItems(MODEL_OPTIONS)
        self.model_combo.setCurrentText(DEFAULT_MODEL)

        self.device_combo = QComboBox()
        self.device_combo.addItems(DEVICE_OPTIONS)
        self.device_combo.setCurrentText(DEFAULT_DEVICE)

        self.language_combo = QComboBox()
        self.language_combo.addItems(LANGUAGE_OPTIONS)
        self.language_combo.setCurrentText(DEFAULT_LANGUAGE)

        self.vad_checkbox = QCheckBox("Enable VAD filtering")
        self.vad_checkbox.setChecked(DEFAULT_VAD_FILTER)
        self.vad_checkbox.setToolTip("Skips parts that look like silence. Disable this if quiet speech is missing.")

        self.vad_threshold_spin = QDoubleSpinBox()
        self.vad_threshold_spin.setLocale(ASCII_NUMBER_LOCALE)
        self.vad_threshold_spin.setRange(0.05, 0.95)
        self.vad_threshold_spin.setSingleStep(0.05)
        self.vad_threshold_spin.setDecimals(2)
        self.vad_threshold_spin.setValue(DEFAULT_VAD_THRESHOLD)
        self.vad_threshold_spin.setToolTip("Lower values keep more quiet speech. Higher values remove more noise.")

        self.vad_min_silence_spin = QSpinBox()
        self.vad_min_silence_spin.setLocale(ASCII_NUMBER_LOCALE)
        self.vad_min_silence_spin.setRange(100, 3000)
        self.vad_min_silence_spin.setSingleStep(100)
        self.vad_min_silence_spin.setSuffix(" ms")
        self.vad_min_silence_spin.setValue(DEFAULT_VAD_MIN_SILENCE_MS)
        self.vad_min_silence_spin.setToolTip("Shorter values split segments more often. Longer values keep phrases together.")

        self.retry_without_vad_checkbox = QCheckBox("Retry without VAD if too few segments")
        self.retry_without_vad_checkbox.setChecked(DEFAULT_RETRY_WITHOUT_VAD)
        self.retry_without_vad_checkbox.setToolTip("Runs a second pass without VAD when the first pass finds too little speech.")

        self.retry_min_segments_spin = QSpinBox()
        self.retry_min_segments_spin.setLocale(ASCII_NUMBER_LOCALE)
        self.retry_min_segments_spin.setRange(1, 50)
        self.retry_min_segments_spin.setValue(DEFAULT_RETRY_MIN_SEGMENTS)
        self.retry_min_segments_spin.setToolTip("Retry when the first result has fewer than this many segments.")

        self.audio_normalize_checkbox = QCheckBox("Normalize audio before transcription")
        self.audio_normalize_checkbox.setChecked(DEFAULT_AUDIO_NORMALIZE)
        self.audio_normalize_checkbox.setToolTip("Uses ffmpeg loudness normalization to make quiet speech easier to detect.")

        self.audio_gain_spin = QDoubleSpinBox()
        self.audio_gain_spin.setLocale(ASCII_NUMBER_LOCALE)
        self.audio_gain_spin.setRange(-12.0, 12.0)
        self.audio_gain_spin.setSingleStep(1.0)
        self.audio_gain_spin.setDecimals(1)
        self.audio_gain_spin.setSuffix(" dB")
        self.audio_gain_spin.setValue(DEFAULT_AUDIO_GAIN_DB)
        self.audio_gain_spin.setToolTip("Extra volume gain after normalization. Try +3 to +6 dB for very quiet audio.")

        self.translation_mode_combo = QComboBox()
        self.translation_mode_combo.addItem("No translation", "none")
        self.translation_mode_combo.addItem("Thai to English", "th_to_en")
        self.translation_mode_combo.addItem("English to Thai", "en_to_th")

        self.open_export_folder_checkbox = QCheckBox("Open export folder after export")
        self.open_export_folder_checkbox.setChecked(DEFAULT_OPEN_EXPORT_FOLDER)

        self.keep_temp_audio_checkbox = QCheckBox("Keep temporary audio file")
        self.keep_temp_audio_checkbox.setChecked(DEFAULT_KEEP_TEMP_AUDIO)

        self.llm_settings_button = QPushButton("LLM Settings")
        self.glossary_manager_button = QPushButton("Glossary Manager")
        self.llm_status_dot = QLabel()
        self.llm_status_dot.setFixedSize(12, 12)
        self.llm_status_text = QLabel()
        self.llm_status_text.setWordWrap(True)
        llm_status_row = QWidget()
        llm_status_layout = QHBoxLayout(llm_status_row)
        llm_status_layout.setContentsMargins(0, 0, 0, 0)
        llm_status_layout.setSpacing(8)
        llm_status_layout.addWidget(self.llm_status_dot, 0, Qt.AlignTop)
        llm_status_layout.addWidget(self.llm_status_text, 1)

        self.initial_prompt_edit = QTextEdit()
        self.initial_prompt_edit.setPlaceholderText(
            "Optional glossary/context, for example:\n"
            "Important words: ekkaphop, galaxy, universe, black hole, big bang"
        )
        self.initial_prompt_edit.setMaximumHeight(90)

        self.replacements_edit = QTextEdit()
        self.replacements_edit.setPlaceholderText(
            "Optional post-processing rules, one per line:\n"
            "wrong text => correct text\n"
            "galaxy misspelling => galaxy"
        )
        self.replacements_edit.setMaximumHeight(100)

        form.addRow("Model", self.model_combo)
        form.addRow("Device", self.device_combo)
        form.addRow("Language", self.language_combo)
        form.addRow("", self.vad_checkbox)
        form.addRow("VAD threshold", self.vad_threshold_spin)
        form.addRow("VAD silence", self.vad_min_silence_spin)
        form.addRow("", self.retry_without_vad_checkbox)
        form.addRow("Retry below segments", self.retry_min_segments_spin)
        form.addRow("", self.audio_normalize_checkbox)
        form.addRow("Audio gain", self.audio_gain_spin)
        form.addRow("Translation", self.translation_mode_combo)
        form.addRow("", self.open_export_folder_checkbox)
        form.addRow("", self.keep_temp_audio_checkbox)
        form.addRow("", self.llm_settings_button)
        form.addRow("LLM status", llm_status_row)
        form.addRow("", self.glossary_manager_button)
        form.addRow("Glossary prompt", self.initial_prompt_edit)
        form.addRow("Replacements", self.replacements_edit)

        export_group = QGroupBox("Export")
        export_layout = QVBoxLayout(export_group)
        export_form = QFormLayout()
        self.export_language_combo = QComboBox()
        self.export_language_combo.addItem("Original transcript", "original")
        export_form.addRow("Export text", self.export_language_combo)
        export_layout.addLayout(export_form)

        self.edit_transcript_checkbox = QCheckBox("Edit translation before export")
        export_layout.addWidget(self.edit_transcript_checkbox)

        self.export_buttons: dict[str, QPushButton] = {}
        for export_format in EXPORT_FORMATS:
            button = QPushButton(f"Export {export_format}")
            self.export_buttons[export_format] = button
            export_layout.addWidget(button)

        layout.addWidget(settings_group)
        layout.addWidget(export_group)
        layout.addWidget(self._build_help_panel())
        layout.addStretch(1)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(panel)
        scroll_area.setMinimumWidth(280)
        scroll_area.setMaximumWidth(380)
        return scroll_area

    def _build_help_panel(self) -> QWidget:
        help_group = QGroupBox("คำอธิบายฟังก์ชัน")
        help_layout = QVBoxLayout(help_group)
        help_text = QTextEdit()
        help_text.setReadOnly(True)
        help_text.setMaximumHeight(190)
        help_text.setPlainText(
            "Model: โมเดลใหญ่แม่นกว่า แต่ช้ากว่า\n"
            "Device: auto/cpu เสถียร, cuda เร็วกว่าเมื่อมี NVIDIA GPU ที่พร้อมใช้\n"
            "Language: ถ้ารู้ภาษาหลัก ให้เลือก thai หรือ english จะนิ่งกว่า auto-detect\n"
            "VAD filtering: ตัดช่วงเงียบ/เสียงรบกวนก่อนถอดเสียง ถ้าคำพูดหายให้ลองปิด\n"
            "VAD threshold: ค่าต่ำจะเก็บเสียงพูดเบาได้มากขึ้น, ค่าสูงจะกรอง noise มากขึ้น\n"
            "VAD silence: ระยะเงียบก่อนตัดเป็น segment ใหม่ ค่าสูงช่วยให้ประโยคไม่แตกถี่\n"
            "Retry without VAD: ถ้าจับเสียงได้น้อย จะลองถอดใหม่แบบไม่ตัด VAD\n"
            "Normalize audio: ปรับความดังให้สมดุล ช่วยเสียงพูดเบา\n"
            "Audio gain: เพิ่ม/ลดเสียงเพิ่มเติม ลอง +3 ถึง +6 dB เมื่อเสียงเบา\n"
            "Glossary prompt: ใส่ชื่อเฉพาะหรือศัพท์เทคนิคที่อยากให้โมเดลรู้\n"
            "Replacements: แก้คำผิดซ้ำ ๆ แบบ wrong => correct\n"
            "Translation: แปลไทยเป็นอังกฤษ หรืออังกฤษเป็นไทยหลังถอดเสียง\n"
            "Digits: เลขไทย ๐-๙ จะถูกแปลงเป็น 0-9 อัตโนมัติ\n"
            "Text edit: ดับเบิลคลิกช่อง Text เพื่อแก้คำผิดได้ทันที\n"
            "Translation edit: เปิด Edit translation before export แล้วดับเบิลคลิกช่อง Translation"
        )
        help_layout.addWidget(help_text)
        return help_group

    def _build_transcript_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        splitter = QSplitter(Qt.Vertical)

        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["#", "Start", "End", "Text", "Translation"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(
            QAbstractItemView.DoubleClicked
            | QAbstractItemView.EditKeyPressed
            | QAbstractItemView.SelectedClicked
        )
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)

        correction_group = self._build_correction_panel()

        preview_container = QWidget()
        preview_layout = QVBoxLayout(preview_container)
        preview_layout.setContentsMargins(0, 0, 0, 0)
        preview_label = QLabel("Transcript Preview (layout only)")
        preview_label.setToolTip(
            "This preview uses subtitle line wrapping, but final font size depends on the subtitle renderer/player."
        )
        self.preview = QTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setLineWrapMode(QTextEdit.WidgetWidth)
        preview_layout.addWidget(preview_label)
        preview_layout.addWidget(self.preview, stretch=1)

        log_container = QWidget()
        log_layout = QVBoxLayout(log_container)
        log_layout.setContentsMargins(0, 0, 0, 0)
        log_label = QLabel("Processing Log")
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(120)
        log_layout.addWidget(log_label)
        log_layout.addWidget(self.log_view)

        preview_and_log = QWidget()
        preview_and_log_layout = QVBoxLayout(preview_and_log)
        preview_and_log_layout.setContentsMargins(0, 0, 0, 0)
        preview_and_log_layout.addWidget(preview_container, stretch=1)
        preview_and_log_layout.addWidget(log_container)

        splitter.addWidget(self.table)
        splitter.addWidget(correction_group)
        splitter.addWidget(preview_and_log)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 2)
        layout.addWidget(splitter)

        return panel

    def _build_correction_panel(self) -> QWidget:
        group = QGroupBox("Correction Review")
        layout = QVBoxLayout(group)

        options_row = QHBoxLayout()
        self.correction_mode_combo = QComboBox()
        self.correction_mode_combo.addItems(CORRECTION_MODES)
        self.correction_mode_combo.setCurrentText("Conservative")
        self.correction_topic_combo = QComboBox()
        self.correction_topic_combo.addItems(TOPICS)
        self.use_glossary_checkbox = QCheckBox("Use glossary")
        self.use_glossary_checkbox.setChecked(True)
        self.use_llm_checkbox = QCheckBox("Use LLM context check")
        self.use_llm_checkbox.setChecked(self.llm_settings.enabled)
        self.use_llm_checkbox.setToolTip("Ask the configured LLM to detect words that look wrong for the surrounding context.")
        self.suspicious_only_checkbox = QCheckBox("Fix only suspicious segments")
        self.suspicious_only_checkbox.setChecked(True)
        self.auto_correction_checkbox = QCheckBox("Auto-check after transcription")
        self.auto_correction_checkbox.setChecked(True)
        self.auto_correction_checkbox.setToolTip(
            "Automatically fill Correction Review after each transcription using rules and the connected LLM."
        )
        self.preserve_names_checkbox = QCheckBox("Preserve names")
        self.preserve_names_checkbox.setChecked(True)
        self.preserve_terms_checkbox = QCheckBox("Preserve technical terms")
        self.preserve_terms_checkbox.setChecked(True)
        options_row.addWidget(QLabel("Mode"))
        options_row.addWidget(self.correction_mode_combo)
        options_row.addWidget(QLabel("Topic"))
        options_row.addWidget(self.correction_topic_combo)
        options_row.addWidget(self.use_glossary_checkbox)
        options_row.addWidget(self.use_llm_checkbox)
        options_row.addWidget(self.suspicious_only_checkbox)
        options_row.addWidget(self.auto_correction_checkbox)
        options_row.addWidget(self.preserve_names_checkbox)
        options_row.addWidget(self.preserve_terms_checkbox)
        layout.addLayout(options_row)

        buttons_row = QHBoxLayout()
        self.analyze_context_button = QPushButton("Analyze Context")
        self.suggest_corrections_button = QPushButton("Suggest Corrections")
        self.suggest_corrections_button.setToolTip(
            "Find likely wrong words and context mismatches. Uses the LLM when enabled."
        )
        self.edit_selected_text_button = QPushButton("Edit Selected Text")
        self.edit_selected_text_button.setToolTip(
            "Select a transcript row and manually edit the recognized text."
        )
        self.accept_selected_button = QPushButton("Accept Selected")
        self.accept_all_button = QPushButton("Accept All")
        self.reject_selected_button = QPushButton("Reject Selected")
        self.mark_correct_button = QPushButton("Mark as Correct")
        self.add_dictionary_button = QPushButton("Add to Dictionary")
        for button in (
            self.analyze_context_button,
            self.suggest_corrections_button,
            self.edit_selected_text_button,
            self.accept_selected_button,
            self.accept_all_button,
            self.reject_selected_button,
            self.mark_correct_button,
            self.add_dictionary_button,
        ):
            buttons_row.addWidget(button)
        layout.addLayout(buttons_row)

        self.correction_table = QTableWidget(0, 8)
        self.correction_table.setHorizontalHeaderLabels(
            ["index", "start", "end", "original text", "suggested correction", "final text", "confidence", "reason"]
        )
        self.correction_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.correction_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.correction_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.correction_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.correction_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.correction_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.Stretch)
        self.correction_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.correction_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeToContents)
        self.correction_table.horizontalHeader().setSectionResizeMode(7, QHeaderView.Stretch)
        layout.addWidget(self.correction_table)
        return group

    def _connect_signals(self) -> None:
        self.open_button.clicked.connect(self.open_video)
        self.start_button.clicked.connect(self.start_transcription)
        self.cancel_button.clicked.connect(self.cancel_transcription)
        self.clear_button.clicked.connect(self.clear_results)
        self.llm_settings_button.clicked.connect(self.open_llm_settings)
        self.glossary_manager_button.clicked.connect(self.open_glossary_manager)
        self.edit_transcript_checkbox.toggled.connect(self.on_edit_mode_toggled)
        self.table.itemChanged.connect(self.on_table_item_changed)
        self.analyze_context_button.clicked.connect(self.analyze_context)
        self.suggest_corrections_button.clicked.connect(self.suggest_corrections)
        self.edit_selected_text_button.clicked.connect(self.edit_selected_transcript_text)
        self.accept_selected_button.clicked.connect(self.accept_selected_correction)
        self.accept_all_button.clicked.connect(self.accept_all_corrections)
        self.reject_selected_button.clicked.connect(self.reject_selected_correction)
        self.mark_correct_button.clicked.connect(self.mark_selected_correct)
        self.add_dictionary_button.clicked.connect(self.add_selected_to_dictionary)
        for export_format, button in self.export_buttons.items():
            button.clicked.connect(lambda checked=False, fmt=export_format: self.export(fmt))

    def _current_settings(self) -> AppSettings:
        return AppSettings(
            model_size=self.model_combo.currentText(),
            device=self.device_combo.currentText(),
            language=self.language_combo.currentText(),
            vad_filter=self.vad_checkbox.isChecked(),
            vad_threshold=self.vad_threshold_spin.value(),
            vad_min_silence_ms=self.vad_min_silence_spin.value(),
            retry_without_vad=self.retry_without_vad_checkbox.isChecked(),
            retry_min_segments=self.retry_min_segments_spin.value(),
            audio_normalize=self.audio_normalize_checkbox.isChecked(),
            audio_gain_db=self.audio_gain_spin.value(),
            translation_mode=str(self.translation_mode_combo.currentData()),
            initial_prompt=self.initial_prompt_edit.toPlainText(),
            replacements_text=self.replacements_edit.toPlainText(),
            open_export_folder=self.open_export_folder_checkbox.isChecked(),
            keep_temp_audio=self.keep_temp_audio_checkbox.isChecked(),
        )

    def _current_correction_options(self) -> CorrectionOptions:
        return CorrectionOptions(
            mode=self.correction_mode_combo.currentText(),
            topic=self.correction_topic_combo.currentText(),
            use_glossary=self.use_glossary_checkbox.isChecked(),
            use_llm=self.use_llm_checkbox.isChecked(),
            suspicious_only=self.suspicious_only_checkbox.isChecked(),
            preserve_names=self.preserve_names_checkbox.isChecked(),
            preserve_technical_terms=self.preserve_terms_checkbox.isChecked(),
        )

    @Slot()
    def open_llm_settings(self) -> None:
        previous_llm_settings = self.llm_settings
        previous_status_state = self.llm_status_state
        previous_status_detail = self.llm_status_detail
        dialog = LLMSettingsDialog(self.llm_settings, self)
        dialog.connection_state_changed.connect(self._set_llm_status)
        if dialog.exec() != QDialog.Accepted:
            self._set_llm_status(previous_status_state, previous_status_detail)
            return
        try:
            self.llm_settings = dialog.current_settings()
            self.llm_settings_manager.save(self.llm_settings)
            self.use_llm_checkbox.setChecked(self.llm_settings.enabled)
            if dialog.connection_state == "online":
                self._set_llm_status("online", dialog.connection_detail)
            elif not self.llm_settings.enabled:
                self._set_llm_status("disabled", dialog.connection_detail)
            else:
                self._set_llm_status(dialog.connection_state, dialog.connection_detail)
            self._set_status(f"LLM settings saved for {self.llm_settings.provider}")
        except UserFacingError as exc:
            self.llm_settings = previous_llm_settings
            self._set_llm_status(previous_status_state, previous_status_detail)
            QMessageBox.critical(self, "Save Failed", str(exc))

    @Slot()
    def open_glossary_manager(self) -> None:
        dialog = GlossaryDialog(self.glossary_entries, self.glossary_manager, self)
        if dialog.exec() != QDialog.Accepted:
            return
        try:
            self.glossary_entries = dialog.current_entries()
            self.glossary_manager.save(self.glossary_entries)
            self._set_status(f"Glossary saved: {len(self.glossary_entries)} entries")
        except UserFacingError as exc:
            QMessageBox.critical(self, "Save Failed", str(exc))

    def _populate_correction_table(self, suggestions: list[CorrectionSuggestion]) -> None:
        self.correction_suggestions = list(suggestions)
        self.correction_table.setRowCount(len(suggestions))
        for row, suggestion in enumerate(suggestions):
            values = (
                str(suggestion.segment_index),
                f"{suggestion.start_seconds:.3f}",
                f"{suggestion.end_seconds:.3f}",
                suggestion.original_text,
                suggestion.suggested_text,
                suggestion.final_text,
                "" if suggestion.confidence is None else f"{suggestion.confidence:.2f}",
                f"{suggestion.source}: {suggestion.reason}",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == 5:
                    item.setFlags(item.flags() | Qt.ItemIsEditable)
                else:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.correction_table.setItem(row, column, item)
        self._set_processing_state(False)

    def _selected_correction_row(self) -> int | None:
        rows = sorted({item.row() for item in self.correction_table.selectedItems()})
        if not rows:
            return None
        row = rows[0]
        return row if 0 <= row < len(self.correction_suggestions) else None

    def _selected_transcript_row(self) -> int | None:
        if not self.result or not self.result.segments:
            return None
        rows = sorted({item.row() for item in self.table.selectedItems()})
        if not rows:
            return None
        row = rows[0]
        return row if 0 <= row < len(self.result.segments) else None

    def _suggestion_from_row(self, row: int) -> CorrectionSuggestion:
        suggestion = self.correction_suggestions[row]
        final_item = self.correction_table.item(row, 5)
        final_text = final_item.text().strip() if final_item else suggestion.final_text
        return replace(suggestion, final_text=final_text or suggestion.suggested_text)

    @Slot()
    def analyze_context(self) -> None:
        if not self.result or not self.result.segments:
            QMessageBox.information(self, "No Transcript", "Run transcription before analyzing context.")
            return
        suggestions = build_rule_based_suggestions(
            self.result.segments,
            self.glossary_entries,
            self._current_correction_options(),
        )
        suspicious_count = sum(1 for segment in self.result.segments if is_suspicious_segment(segment, self.glossary_entries)[0])
        self._populate_correction_table(suggestions)
        self._set_status(f"Context analysis complete: {suspicious_count} suspicious segment(s), {len(suggestions)} suggestion(s)")

    @Slot()
    def suggest_corrections(self) -> None:
        self._run_correction_suggestions(auto_trigger=False)

    @Slot()
    def edit_selected_transcript_text(self) -> None:
        row = self._selected_transcript_row()
        if row is None or not self.result:
            QMessageBox.information(self, "No Selection", "Select a transcript row first.")
            return

        segment = self.result.segments[row]
        updated_text, accepted = QInputDialog.getMultiLineText(
            self,
            "Edit Transcript Text",
            f"Segment {segment.segment_id}",
            segment.text,
        )
        if not accepted:
            self._set_status("Manual text edit canceled")
            return

        normalized_value = self._replace_segment_from_edit(row, 3, updated_text)
        if normalized_value is None:
            return

        item = self.table.item(row, 3)
        if item is not None:
            self._updating_table = True
            item.setText(normalized_value)
            self._updating_table = False
        self._set_status(f"Transcript text updated for segment {segment.segment_id}")

    def _run_correction_suggestions(self, auto_trigger: bool) -> None:
        if not self.result or not self.result.segments:
            if not auto_trigger:
                QMessageBox.information(self, "No Transcript", "Run transcription before suggesting corrections.")
            return
        if self.correction_thread is not None:
            if not auto_trigger:
                QMessageBox.information(self, "Correction Running", "A correction check is already running.")
            return

        options = self._current_correction_options()
        self.correction_thread = QThread(self)
        self.correction_worker = CorrectionWorker(
            self.result.segments,
            self.glossary_entries,
            options,
            self.llm_settings,
            auto_trigger,
        )
        self.correction_worker.moveToThread(self.correction_thread)
        self.correction_thread.started.connect(self.correction_worker.run)
        self.correction_worker.progress_changed.connect(self.on_correction_progress_changed)
        self.correction_worker.finished.connect(self.correction_thread.quit)
        self.correction_worker.failed.connect(self.correction_thread.quit)
        self.correction_worker.finished.connect(self.on_correction_finished)
        self.correction_worker.failed.connect(self.on_correction_failed)
        self.correction_worker.finished.connect(self.correction_worker.deleteLater)
        self.correction_worker.failed.connect(self.correction_worker.deleteLater)
        self.correction_thread.finished.connect(self._correction_thread_finished)
        self.correction_thread.finished.connect(self.correction_thread.deleteLater)
        if options.use_llm and self.llm_settings.enabled:
            self._set_llm_status("checking", "Sending correction request to LLM...")
        self._set_processing_state(True)
        self._set_status("Starting correction check")
        self.correction_thread.start()

    @Slot(str)
    def on_correction_progress_changed(self, message: str) -> None:
        self._set_status(message)

    @Slot(object)
    def on_correction_finished(self, payload: dict) -> None:
        suggestions = payload["suggestions"]
        self._populate_correction_table(suggestions)
        if payload["used_llm"]:
            self._set_llm_status(payload["llm_status_state"], payload["llm_status_detail"])
            if payload["llm_disabled"]:
                self._append_log("LLM correction skipped because LLM features are disabled.")
                if not payload["auto_trigger"]:
                    QMessageBox.information(self, "LLM Disabled", "Enable LLM features in LLM Settings first.")
            elif payload["llm_error_detail"]:
                self._append_log(f"{payload['llm_error']} {payload['llm_error_detail']}")
                if not payload["auto_trigger"]:
                    QMessageBox.critical(self, "Correction Failed", payload["llm_error_detail"])
            else:
                self._append_log(
                    f"LLM provider {self.llm_settings.provider} reviewed {payload['reviewed_count']} segment(s) "
                    f"and returned {payload['llm_count']} suggestion(s)."
                )

        status_message = f"Correction suggestions ready: {len(suggestions)} item(s), mode {payload['mode']}"
        if payload["auto_trigger"]:
            status_message = f"Auto correction review ready: {len(suggestions)} item(s), mode {payload['mode']}"
        if suggestions:
            status_message += ". Review and accept corrections before export."
        if payload["llm_error"]:
            status_message += f" {payload['llm_error']}"
        self._set_status(status_message)

    @Slot(str)
    def on_correction_failed(self, message: str) -> None:
        self._set_status("Correction check failed")
        self._append_log(message)
        QMessageBox.critical(self, "Correction Failed", message)

    @Slot()
    def _correction_thread_finished(self) -> None:
        self.correction_thread = None
        self.correction_worker = None
        self._set_processing_state(False)

    def _refresh_llm_status_from_settings(self) -> None:
        if not self.llm_settings.enabled:
            self._set_llm_status("disabled", "Disconnected. Open LLM Settings and press Connect.")
            return
        try:
            provider = create_provider(self.llm_settings)
            provider.validate()
        except UserFacingError as exc:
            self._set_llm_status("offline", str(exc))
            return
        self._set_llm_status("unknown", f"Configured for {self.llm_settings.provider}. Press Connect in LLM Settings to verify.")

    def _set_llm_status(self, state: str, detail: str) -> None:
        palette = {
            "disabled": ("#9ca3af", "Disabled"),
            "unknown": ("#6b7280", "Not checked"),
            "checking": ("#f59e0b", "Checking"),
            "online": ("#16a34a", "Online"),
            "offline": ("#dc2626", "Offline"),
        }
        color, label = palette.get(state, palette["unknown"])
        self.llm_status_state = state
        self.llm_status_detail = detail
        self.llm_status_dot.setStyleSheet(
            f"background-color: {color}; border-radius: 6px; min-width: 12px; min-height: 12px;"
        )
        self.llm_status_text.setText(label)
        self.llm_status_text.setToolTip(detail)
        self.llm_status_dot.setToolTip(detail)

    @Slot()
    def accept_selected_correction(self) -> None:
        row = self._selected_correction_row()
        if row is None:
            QMessageBox.information(self, "No Selection", "Select a correction row first.")
            return
        self._apply_correction_rows([row])

    @Slot()
    def accept_all_corrections(self) -> None:
        if not self.correction_suggestions:
            return
        self._apply_correction_rows(list(range(len(self.correction_suggestions))))

    def _apply_correction_rows(self, rows: list[int]) -> None:
        if not self.result:
            return
        updated_segments = list(self.result.segments)
        by_segment_id = {segment.segment_id: index for index, segment in enumerate(updated_segments)}
        accepted = 0
        for row in rows:
            suggestion = self._suggestion_from_row(row)
            segment_row = by_segment_id.get(suggestion.segment_index)
            if segment_row is None:
                continue
            updated_segments[segment_row] = apply_suggestion(updated_segments[segment_row], suggestion, approved=True)
            accepted += 1
        self.result = replace(self.result, segments=updated_segments)
        self._populate_transcript(updated_segments)
        for row in sorted(rows, reverse=True):
            if 0 <= row < len(self.correction_suggestions):
                self.correction_suggestions.pop(row)
                self.correction_table.removeRow(row)
        self._set_processing_state(False)
        self._set_status(f"Accepted {accepted} correction(s)")

    @Slot()
    def reject_selected_correction(self) -> None:
        row = self._selected_correction_row()
        if row is None:
            QMessageBox.information(self, "No Selection", "Select a correction row first.")
            return
        self.correction_suggestions.pop(row)
        self.correction_table.removeRow(row)
        self._set_processing_state(False)
        self._set_status("Correction rejected")

    @Slot()
    def mark_selected_correct(self) -> None:
        if not self.result:
            return
        rows = sorted({item.row() for item in self.table.selectedItems()})
        if not rows:
            QMessageBox.information(self, "No Selection", "Select a transcript row first.")
            return
        row = rows[0]
        if row >= len(self.result.segments):
            return
        updated = list(self.result.segments)
        updated[row] = replace(updated[row], is_locked=True, is_user_approved=True, correction_reason="Marked correct by user")
        self.result = replace(self.result, segments=updated)
        self._set_status(f"Segment {updated[row].segment_id} marked as correct")

    @Slot()
    def add_selected_to_dictionary(self) -> None:
        row = self._selected_correction_row()
        if row is None:
            QMessageBox.information(self, "No Selection", "Select a correction row first.")
            return
        suggestion = self._suggestion_from_row(row)
        entry = GlossaryEntry(
            wrong_form=suggestion.original_text,
            correct_form=suggestion.final_text or suggestion.suggested_text,
            note=f"Added from correction: {suggestion.reason}",
            scope="project",
        ).normalized()
        if not entry.wrong_form or not entry.correct_form:
            return
        self.glossary_entries.append(entry)
        try:
            self.glossary_manager.save(self.glossary_entries)
            self._set_status(f"Added glossary entry: {entry.wrong_form} -> {entry.correct_form}")
        except UserFacingError as exc:
            QMessageBox.critical(self, "Glossary Save Failed", str(exc))

    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)
        self.statusBar().showMessage(message)
        self._append_log(message)

    def _append_log(self, message: str) -> None:
        if hasattr(self, "log_view"):
            self.log_view.append(message)

    def _set_export_buttons_enabled(self, enabled: bool) -> None:
        for button in self.export_buttons.values():
            button.setEnabled(enabled)

    def _set_correction_controls_enabled(self, enabled: bool) -> None:
        self.correction_mode_combo.setEnabled(enabled)
        self.correction_topic_combo.setEnabled(enabled)
        self.use_glossary_checkbox.setEnabled(enabled)
        self.use_llm_checkbox.setEnabled(enabled)
        self.suspicious_only_checkbox.setEnabled(enabled)
        self.preserve_names_checkbox.setEnabled(enabled)
        self.preserve_terms_checkbox.setEnabled(enabled)
        self.correction_table.setEnabled(enabled)

    def _set_processing_state(self, processing: bool) -> None:
        processing = processing or self.thread is not None or self.correction_thread is not None
        is_transcribing = self.thread is not None and self.worker is not None
        has_result = bool(self.result and self.result.segments)
        has_suggestions = bool(self.correction_suggestions)

        self.open_button.setEnabled(not processing)
        self.start_button.setEnabled((not processing) and self.selected_video_path is not None)
        self.cancel_button.setEnabled(processing and is_transcribing)
        self.clear_button.setEnabled(not processing)
        self.model_combo.setEnabled(not processing)
        self.device_combo.setEnabled(not processing)
        self.language_combo.setEnabled(not processing)
        self.vad_checkbox.setEnabled(not processing)
        self.vad_threshold_spin.setEnabled(not processing)
        self.vad_min_silence_spin.setEnabled(not processing)
        self.retry_without_vad_checkbox.setEnabled(not processing)
        self.retry_min_segments_spin.setEnabled(not processing)
        self.audio_normalize_checkbox.setEnabled(not processing)
        self.audio_gain_spin.setEnabled(not processing)
        self.translation_mode_combo.setEnabled(not processing)
        self.keep_temp_audio_checkbox.setEnabled(not processing)
        self.open_export_folder_checkbox.setEnabled(not processing)
        self.initial_prompt_edit.setEnabled(not processing)
        self.replacements_edit.setEnabled(not processing)
        self.llm_settings_button.setEnabled(not processing)
        self.glossary_manager_button.setEnabled(not processing)
        self.auto_correction_checkbox.setEnabled(not processing)
        self._set_correction_controls_enabled((not processing) and has_result)
        self.analyze_context_button.setEnabled((not processing) and has_result)
        self.suggest_corrections_button.setEnabled((not processing) and has_result)
        self.edit_selected_text_button.setEnabled((not processing) and has_result)
        self.accept_selected_button.setEnabled((not processing) and has_suggestions)
        self.accept_all_button.setEnabled((not processing) and has_suggestions)
        self.reject_selected_button.setEnabled((not processing) and has_suggestions)
        self.mark_correct_button.setEnabled((not processing) and has_result)
        self.add_dictionary_button.setEnabled((not processing) and has_suggestions)
        self.export_language_combo.setEnabled((not processing) and has_result)
        self.edit_transcript_checkbox.setEnabled((not processing) and has_result)
        self._set_export_buttons_enabled((not processing) and has_result)

    @Slot()
    def open_video(self) -> None:
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            "Open Video",
            str(Path.home()),
            VIDEO_FILE_DIALOG_FILTER,
        )
        if not file_name:
            self._set_status("No video selected")
            return

        video_path = Path(file_name)
        try:
            validate_video_file(video_path)
        except UserFacingError as exc:
            QMessageBox.warning(self, "Unsupported Video", str(exc))
            self._set_status("Unsupported video file")
            return

        self.selected_video_path = video_path
        self._cleanup_current_result()
        self.result = None
        self._clear_transcript_view()
        self._clear_log()
        self.progress_bar.setValue(0)
        self.selected_file_label.setText(str(video_path))
        self._set_processing_state(False)
        self._set_status("Video selected")

    @Slot()
    def start_transcription(self) -> None:
        if self.thread is not None:
            QMessageBox.information(self, "Transcription Running", "A transcription job is already running.")
            return

        if self.selected_video_path is None:
            QMessageBox.warning(self, "No Video Selected", "Please select a video file before starting transcription.")
            self._set_status("No video selected")
            return

        try:
            validate_video_file(self.selected_video_path)
        except UserFacingError as exc:
            QMessageBox.warning(self, "Invalid Video", str(exc))
            self._set_status("Invalid video")
            return

        self._cleanup_current_result()
        self.result = None
        self._clear_transcript_view()
        self._clear_log()
        self.progress_bar.setValue(0)
        self._set_processing_state(True)
        self._set_status("Starting transcription")

        self.thread = QThread(self)
        self.worker = TranscriptionWorker(self.selected_video_path, self._current_settings())
        self.worker.moveToThread(self.thread)
        self._set_processing_state(True)

        self.thread.started.connect(self.worker.run)
        self.worker.progress_changed.connect(self.on_progress_changed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.worker.canceled.connect(self.thread.quit)
        self.worker.finished.connect(self.on_transcription_finished)
        self.worker.failed.connect(self.on_transcription_failed)
        self.worker.canceled.connect(self.on_transcription_canceled)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.failed.connect(self.worker.deleteLater)
        self.worker.canceled.connect(self.worker.deleteLater)
        self.thread.finished.connect(self._thread_finished)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    @Slot(bool)
    def on_edit_mode_toggled(self, enabled: bool) -> None:
        self._set_table_editing_enabled(enabled)
        if enabled:
            self._set_status("Translation edit mode enabled. Text cells are always editable by double-click.")
        elif self.result and self.result.segments:
            self._set_status("Translation edit mode disabled. Text cells are still editable by double-click.")

    @Slot()
    def cancel_transcription(self) -> None:
        if self.thread is None or self.worker is None:
            return
        self.cancel_button.setEnabled(False)
        self._set_status("Cancel requested. Waiting for the current processing step to stop.")
        self.worker.request_cancel()

    @Slot(int, str)
    def on_progress_changed(self, value: int, message: str) -> None:
        self.progress_bar.setValue(max(0, min(100, value)))
        self._set_status(message)

    @Slot(object)
    def on_transcription_finished(self, result: TranscriptionResult) -> None:
        self.result = result
        self._populate_transcript(result.segments)
        self._update_export_language_choices()
        self._set_export_buttons_enabled(bool(result.segments))
        elapsed = format_elapsed(result.elapsed_seconds)
        language = result.detected_language or "unknown"
        audio_note = f"\nPreserved audio: {result.audio_path}" if result.audio_path else ""
        warning_note = f"\n\nWarning: {result.warning_message}" if result.warning_message else ""
        message = f"Transcription complete: {result.segment_count} segments, elapsed {elapsed}, language {language}"
        self._set_status(message)
        if result.segments:
            if self.auto_correction_checkbox.isChecked():
                self._append_log("Auto-checking transcript for correction review")
                self._run_correction_suggestions(auto_trigger=True)
            QMessageBox.information(self, "Transcription Complete", message + audio_note + warning_note)
        else:
            QMessageBox.warning(
                self,
                "No Speech Detected",
                "Transcription completed, but no speech segments were detected. "
                "Try disabling VAD filtering or checking that the video has clear audio."
                + audio_note
                + warning_note,
            )

    @Slot(str)
    def on_transcription_failed(self, message: str) -> None:
        self.result = None
        self._clear_transcript_view()
        self.progress_bar.setValue(0)
        self._set_status("Transcription failed")
        self._append_log(message)
        QMessageBox.critical(self, "Transcription Failed", message)

    @Slot(str)
    def on_transcription_canceled(self, message: str) -> None:
        self.result = None
        self._clear_transcript_view()
        self.progress_bar.setValue(0)
        self._set_status("Transcription canceled")
        self._append_log(message)
        QMessageBox.information(self, "Transcription Canceled", message)

    @Slot()
    def _thread_finished(self) -> None:
        self.thread = None
        self.worker = None
        self._set_processing_state(False)

    def _populate_transcript(self, segments: list[TranscriptSegment]) -> None:
        self._updating_table = True
        self.table.setRowCount(len(segments))
        for row_index, segment in enumerate(segments):
            for column_index, value in enumerate(table_row(segment)):
                item = QTableWidgetItem(value)
                if column_index == 0:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                item.setFlags(self._table_item_flags(item, column_index))
                self.table.setItem(row_index, column_index, item)
        self._updating_table = False
        self._set_table_editing_enabled(self.edit_transcript_checkbox.isChecked())
        self.preview.setPlainText(preview_text(segments))

    def _clear_transcript_view(self) -> None:
        self._updating_table = True
        self.table.setRowCount(0)
        self._updating_table = False
        self.correction_suggestions = []
        self.correction_table.setRowCount(0)
        self.preview.clear()
        self._reset_export_language_choices()
        self.edit_transcript_checkbox.setChecked(False)
        self.edit_transcript_checkbox.setEnabled(False)
        self._set_export_buttons_enabled(False)

    def _clear_log(self) -> None:
        if hasattr(self, "log_view"):
            self.log_view.clear()

    @Slot()
    def clear_results(self) -> None:
        if self.thread is not None:
            QMessageBox.information(self, "Transcription Running", "Wait for the current transcription to finish before clearing.")
            return
        self._cleanup_current_result()
        self.result = None
        self.selected_video_path = None
        self.selected_file_label.setText("No video selected")
        self.progress_bar.setValue(0)
        self._clear_transcript_view()
        self._clear_log()
        self._set_processing_state(False)
        self._set_status("Cleared")

    def _cleanup_current_result(self) -> None:
        if not self.result:
            return
        cleanup_workspace(self.result.workspace_dir)
        cleanup_empty_temp_roots()

    def _table_item_flags(self, item: QTableWidgetItem, column_index: int):
        flags = item.flags()
        if column_index == 3:
            return flags | Qt.ItemIsEditable
        if self.edit_transcript_checkbox.isChecked() and column_index == 4:
            return flags | Qt.ItemIsEditable
        return flags & ~Qt.ItemIsEditable

    def _set_table_editing_enabled(self, enabled: bool) -> None:
        edit_triggers = (
            QAbstractItemView.DoubleClicked
            | QAbstractItemView.EditKeyPressed
            | QAbstractItemView.SelectedClicked
        )
        self.table.setEditTriggers(edit_triggers)

        for row_index in range(self.table.rowCount()):
            for column_index in range(self.table.columnCount()):
                item = self.table.item(row_index, column_index)
                if item is not None:
                    item.setFlags(self._table_item_flags(item, column_index))

    def _replace_segment_from_edit(self, row_index: int, column_index: int, value: str) -> str | None:
        if not self.result or row_index < 0 or row_index >= len(self.result.segments):
            return None
        if column_index not in (3, 4):
            return None

        old_segment = self.result.segments[row_index]
        if column_index == 3:
            new_segment = replace(old_segment, text=value.strip())
            normalized_value = new_segment.text
        else:
            new_segment = replace(old_segment, translation_text=value.strip())
            normalized_value = new_segment.translation_text

        updated_segments = list(self.result.segments)
        updated_segments[row_index] = new_segment
        self.result = replace(self.result, segments=updated_segments)
        self.preview.setPlainText(preview_text(updated_segments))
        self._update_export_language_choices()
        return normalized_value

    @Slot(QTableWidgetItem)
    def on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating_table:
            return
        normalized_value = self._replace_segment_from_edit(item.row(), item.column(), item.text())
        if normalized_value is not None and normalized_value != item.text():
            self._updating_table = True
            item.setText(normalized_value)
            self._updating_table = False

    def _reset_export_language_choices(self) -> None:
        self.export_language_combo.blockSignals(True)
        self.export_language_combo.clear()
        self.export_language_combo.addItem("Original transcript", "original")
        self.export_language_combo.blockSignals(False)

    def _update_export_language_choices(self) -> None:
        current_data = self.export_language_combo.currentData()
        self._reset_export_language_choices()

        if not self.result:
            return

        has_translation = any(segment.translation_text.strip() for segment in self.result.segments)
        if not has_translation:
            return

        target_name = translation_target_name(self.result.translation_mode)
        label = f"Translated transcript ({target_name})" if target_name else "Translated transcript"
        self.export_language_combo.addItem(label, "translated")

        if current_data == "translated":
            self.export_language_combo.setCurrentIndex(1)

    def _selected_export_segments(self) -> list[TranscriptSegment]:
        if not self.result:
            return []

        export_translation = self.export_language_combo.currentData() == "translated"
        if not export_translation:
            return self.result.segments

        translated_segments = [
            TranscriptSegment(
                segment_id=segment.segment_id,
                start_seconds=segment.start_seconds,
                end_seconds=segment.end_seconds,
                text=segment.translation_text.strip(),
            )
            for segment in self.result.segments
            if segment.translation_text.strip()
        ]
        if not translated_segments:
            raise UserFacingError(
                "No translated transcript is available. Select a translation direction and run transcription again "
                "before exporting translated text."
            )
        return translated_segments

    @Slot(str)
    def export(self, export_format: str) -> None:
        if not self.result or not self.result.segments:
            QMessageBox.warning(self, "Nothing to Export", "There are no transcript segments to export.")
            return

        if self.correction_suggestions:
            reply = QMessageBox.question(
                self,
                "Pending Corrections",
                "There are correction suggestions that have not been accepted. "
                "Export anyway using the current transcript text?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                self._set_status("Export canceled because correction suggestions are still pending")
                return

        extension = EXPORT_EXTENSIONS[export_format]
        default_stem = default_export_stem(self.selected_video_path or self.result.source_video)
        if self.export_language_combo.currentData() == "translated":
            default_stem += f"_{translation_target_suffix(self.result.translation_mode)}"
        default_name = default_stem + extension
        file_name, _ = QFileDialog.getSaveFileName(
            self,
            f"Export {export_format}",
            str(Path.home() / default_name),
            f"{export_format} files (*{extension})",
        )
        if not file_name:
            self._set_status("Export canceled")
            return

        export_path = Path(file_name)
        if export_path.suffix.lower() != extension:
            export_path = export_path.with_suffix(extension)

        try:
            export_segments = self._selected_export_segments()
            written_path = export_transcript(export_segments, export_path, export_format)
            self._set_status(f"Exported {export_format}: {written_path}")
            QMessageBox.information(self, "Export Complete", f"Exported {export_format} file:\n{written_path}")
            if self.open_export_folder_checkbox.isChecked():
                open_folder(written_path)
        except UserFacingError as exc:
            QMessageBox.critical(self, "Export Failed", str(exc))
            self._set_status("Export failed")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self.thread is not None:
            QMessageBox.information(
                self,
                "Transcription Running",
                "A transcription job is still running. Wait for it to finish before closing the application.",
            )
            event.ignore()
            return

        self._cleanup_current_result()
        QApplication.processEvents()
        event.accept()
