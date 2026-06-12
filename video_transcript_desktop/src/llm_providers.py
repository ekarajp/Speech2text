"""LLM provider adapters used by correction features."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .llm_settings import LLMSettings
from .utils import UserFacingError


@dataclass(frozen=True)
class LLMResponse:
    text: str
    raw: dict


class LLMProviderError(UserFacingError):
    """Raised for provider configuration, network, or response errors."""


class LLMRequestTimeoutError(LLMProviderError):
    """Raised when a provider request exceeds the configured timeout."""


class BaseLLMProvider(ABC):
    name = "base"
    json_only_instruction = (
        "Return only valid JSON. Do not include markdown fences, reasoning, analysis, or <think> tags."
    )

    def __init__(self, settings: LLMSettings) -> None:
        self.settings = settings

    def validate(self) -> None:
        if not self.settings.api_key_or_env():
            raise LLMProviderError(
                f"Missing API key for {self.settings.provider}. Enter it in LLM Settings or set the provider environment variable."
            )
        if not self.settings.model_name.strip():
            raise LLMProviderError("Model name is required.")
        if not self.settings.base_url.strip():
            raise LLMProviderError("Base URL / endpoint is required.")

    @abstractmethod
    def complete_json(self, prompt: str) -> LLMResponse:
        raise NotImplementedError

    def test_connection(self) -> str:
        self.validate()
        response = self.complete_json('Return exactly this JSON: {"ok": true}')
        if not response.text.strip():
            raise LLMProviderError("Provider returned an empty response.")
        return "Connection test succeeded."

    def _post_json(self, url: str, payload: dict, headers: dict[str, str]) -> dict:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.settings.timeout_seconds) as response:
                body = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:600]
            raise LLMProviderError(f"{self.settings.provider} request failed with HTTP {exc.code}.\n\nDetails: {detail}") from exc
        except urllib.error.URLError as exc:
            raise LLMProviderError(f"Network error while calling {self.settings.provider}: {exc.reason}") from exc
        except socket.timeout as exc:
            raise LLMRequestTimeoutError(
                f"{self.settings.provider} request timed out after {self.settings.timeout_seconds} seconds."
            ) from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise LLMProviderError(f"{self.settings.provider} returned non-JSON response.") from exc
        if not isinstance(parsed, dict):
            raise LLMProviderError(f"{self.settings.provider} returned an unexpected response shape.")
        return parsed


class OpenAICompatibleProvider(BaseLLMProvider):
    name = "openai-compatible"

    def complete_json(self, prompt: str) -> LLMResponse:
        self.validate()
        url = self.settings.base_url.rstrip("/") + "/chat/completions"
        payload = {
            "model": self.settings.model_name,
            "messages": [
                {"role": "system", "content": self.json_only_instruction},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        raw = self._post_json(
            url,
            payload,
            {"Authorization": f"Bearer {self.settings.api_key_or_env()}", "Content-Type": "application/json"},
        )
        try:
            text = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError("OpenAI-compatible response did not contain choices[0].message.content.") from exc
        return LLMResponse(text=str(text), raw=raw)


class GeminiProvider(BaseLLMProvider):
    name = "gemini"

    def complete_json(self, prompt: str) -> LLMResponse:
        self.validate()
        base = self.settings.base_url.rstrip("/")
        model = self.settings.model_name.strip()
        url = f"{base}/models/{model}:generateContent?key={self.settings.api_key_or_env()}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.settings.temperature,
                "maxOutputTokens": self.settings.max_tokens,
                "responseMimeType": "application/json",
            },
        }
        raw = self._post_json(url, payload, {"Content-Type": "application/json"})
        try:
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError("Gemini response did not contain candidates[0].content.parts[0].text.") from exc
        return LLMResponse(text=str(text), raw=raw)


class AnthropicProvider(BaseLLMProvider):
    name = "anthropic"

    def complete_json(self, prompt: str) -> LLMResponse:
        self.validate()
        url = self.settings.base_url.rstrip("/") + "/messages"
        payload = {
            "model": self.settings.model_name,
            "max_tokens": self.settings.max_tokens,
            "temperature": self.settings.temperature,
            "system": self.json_only_instruction,
            "messages": [{"role": "user", "content": prompt}],
        }
        raw = self._post_json(
            url,
            payload,
            {
                "x-api-key": self.settings.api_key_or_env(),
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
        )
        try:
            text = raw["content"][0]["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMProviderError("Anthropic response did not contain content[0].text.") from exc
        return LLMResponse(text=str(text), raw=raw)


class MinimaxProvider(OpenAICompatibleProvider):
    """Minimax adapter.

    Minimax deployments may expose OpenAI-compatible chat completions. This
    adapter keeps endpoint/model configurable and falls back to common Minimax
    response fields when the response is not fully OpenAI-shaped.
    """

    name = "minimax"

    def complete_json(self, prompt: str) -> LLMResponse:
        self.validate()
        url = self.settings.base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        payload = {
            "model": self.settings.model_name,
            "messages": [
                {"role": "system", "content": self.json_only_instruction},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "stream": False,
        }
        raw = self._post_json(
            url,
            payload,
            {"Authorization": f"Bearer {self.settings.api_key_or_env()}", "Content-Type": "application/json"},
        )
        try:
            text = raw["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            text = raw.get("reply") or raw.get("output") or raw.get("text")
        if not text:
            raise LLMProviderError(
                "Minimax response did not contain OpenAI-compatible choices content or a known Minimax text field. "
                "Check that the endpoint supports chat completions."
            )
        return LLMResponse(text=str(text), raw=raw)


def create_provider(settings: LLMSettings) -> BaseLLMProvider:
    provider = settings.normalized_provider()
    if provider == "gemini":
        return GeminiProvider(settings)
    if provider == "anthropic":
        return AnthropicProvider(settings)
    if provider == "minimax":
        return MinimaxProvider(settings)
    return OpenAICompatibleProvider(settings)
