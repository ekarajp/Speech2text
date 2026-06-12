"""Persistent LLM provider settings.

Settings are stored separately from transcription options so older app
configuration and workflows keep working when LLM features are disabled.
Context-window batching values use approximate character counts because the
desktop app does not depend on a model-specific tokenizer.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from .utils import UserFacingError

LLM_SETTINGS_VERSION = 4

LLM_MAX_OUTPUT_TOKENS_LIMIT = 32768
LLM_CONTEXT_MAX_CHARS_LIMIT = 64000


PROVIDERS = ("openai-compatible", "gemini", "anthropic", "minimax")

ENV_API_KEYS = {
    "openai-compatible": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "minimax": "MINIMAX_API_KEY",
}

DEFAULT_BASE_URLS = {
    "openai-compatible": "https://api.openai.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "anthropic": "https://api.anthropic.com/v1",
    "minimax": "https://api.minimax.io/v1",
}

DEFAULT_MODELS = {
    "openai-compatible": "gpt-4o-mini",
    "gemini": "gemini-1.5-flash",
    "anthropic": "claude-3-5-haiku-latest",
    "minimax": "MiniMax-M2.7",
}

def user_data_dir() -> Path:
    root = os.environ.get("APPDATA")
    if root:
        base = Path(root)
    else:
        base = Path.home() / ".config"
    return base / "VideoTranscriptDesktop"


@dataclass(frozen=True)
class LLMSettings:
    enabled: bool = False
    provider: str = "minimax"
    model_name: str = DEFAULT_MODELS["minimax"]
    api_key: str = ""
    base_url: str = DEFAULT_BASE_URLS["minimax"]
    timeout_seconds: int = 120
    temperature: float = 0.1
    max_tokens: int = 4096
    context_window_max_chars: int = 24000
    context_window_min_chars: int = 6000
    context_window_overlap_chars: int = 1000
    use_streaming: bool = False

    def normalized_provider(self) -> str:
        return self.provider if self.provider in PROVIDERS else "minimax"

    def api_key_or_env(self) -> str:
        if self.api_key.strip():
            return self.api_key.strip()
        return os.environ.get(ENV_API_KEYS.get(self.normalized_provider(), ""), "").strip()


class LLMSettingsManager:
    """Load and save LLM settings without touching existing app options."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (user_data_dir() / "llm_settings.json")

    def load(self) -> LLMSettings:
        if not self.path.exists():
            return LLMSettings()

        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise UserFacingError(f"Could not load LLM settings.\n\nDetails: {exc}") from exc

        if not isinstance(raw, dict):
            return LLMSettings()

        provider = str(raw.get("provider") or "minimax")
        if provider not in PROVIDERS:
            provider = "minimax"

        raw_version = int(raw.get("version", 1)) if isinstance(raw.get("version", 1), int) else 1
        max_chars = max(1000, int(raw.get("context_window_max_chars", 24000)))
        if raw_version < 4 and max_chars == 64000:
            max_chars = 24000
        max_chars = min(max_chars, LLM_CONTEXT_MAX_CHARS_LIMIT)
        min_chars = max(1000, int(raw.get("context_window_min_chars", 6000)))
        if raw_version < 4 and min_chars == 12000:
            min_chars = 6000
        if min_chars > max_chars:
            min_chars = max_chars
        overlap_chars = max(0, int(raw.get("context_window_overlap_chars", 1000)))
        if raw_version < 4 and overlap_chars == 4000:
            overlap_chars = 1000
        overlap_chars = min(overlap_chars, max(0, min_chars - 1000))
        timeout_seconds = max(1, int(raw.get("timeout_seconds", 300)))
        if raw_version < LLM_SETTINGS_VERSION and timeout_seconds == 30:
            timeout_seconds = 300
        if raw_version < 4 and timeout_seconds == 300:
            timeout_seconds = 120
        max_tokens = max(1, int(raw.get("max_tokens", 4096)))
        if raw_version < 3 and max_tokens == 1024:
            max_tokens = 4096
        max_tokens = min(max_tokens, LLM_MAX_OUTPUT_TOKENS_LIMIT)

        return LLMSettings(
            enabled=bool(raw.get("enabled", False)),
            provider=provider,
            model_name=str(raw.get("model_name") or DEFAULT_MODELS[provider]),
            api_key=str(raw.get("api_key") or ""),
            base_url=str(raw.get("base_url") or DEFAULT_BASE_URLS[provider]),
            timeout_seconds=timeout_seconds,
            temperature=float(raw.get("temperature", 0.1)),
            max_tokens=max_tokens,
            context_window_max_chars=max_chars,
            context_window_min_chars=min_chars,
            context_window_overlap_chars=overlap_chars,
            use_streaming=bool(raw.get("use_streaming", False)),
        )

    def save(self, settings: LLMSettings) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"version": LLM_SETTINGS_VERSION, **asdict(settings)}
            self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            raise UserFacingError(f"Could not save LLM settings.\n\nDetails: {exc}") from exc
