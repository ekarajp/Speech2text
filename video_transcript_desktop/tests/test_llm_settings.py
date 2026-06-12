import json
import tempfile
import unittest
from pathlib import Path

from src.llm_settings import LLM_CONTEXT_MAX_CHARS_LIMIT, LLMSettings, LLMSettingsManager


class LLMSettingsTests(unittest.TestCase):
    def test_default_max_tokens_is_large_enough_for_correction_batches(self) -> None:
        self.assertEqual(LLMSettings().max_tokens, 4096)
        self.assertEqual(LLMSettings().timeout_seconds, 120)
        self.assertEqual(LLMSettings().context_window_max_chars, 24000)
        self.assertEqual(LLMSettings().context_window_min_chars, 6000)
        self.assertEqual(LLMSettings().context_window_overlap_chars, 1000)

    def test_old_default_max_tokens_migrates_to_larger_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "llm_settings.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 2,
                        "enabled": True,
                        "provider": "minimax",
                        "model_name": "MiniMax-M2.7",
                        "api_key": "",
                        "base_url": "https://api.minimax.io/v1",
                        "timeout_seconds": 300,
                        "temperature": 0.1,
                        "max_tokens": 1024,
                    }
                ),
                encoding="utf-8",
            )

            settings = LLMSettingsManager(path).load()

        self.assertEqual(settings.max_tokens, 4096)
        self.assertEqual(settings.timeout_seconds, 120)

    def test_old_default_context_window_migrates_to_safer_batch_size(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "llm_settings.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 3,
                        "provider": "minimax",
                        "context_window_max_chars": 64000,
                        "context_window_min_chars": 12000,
                        "context_window_overlap_chars": 4000,
                    }
                ),
                encoding="utf-8",
            )

            settings = LLMSettingsManager(path).load()

        self.assertEqual(settings.context_window_max_chars, 24000)
        self.assertEqual(settings.context_window_min_chars, 6000)
        self.assertEqual(settings.context_window_overlap_chars, 1000)

    def test_context_and_output_limits_are_clamped_when_loading_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "llm_settings.json"
            path.write_text(
                json.dumps(
                    {
                        "version": 4,
                        "provider": "minimax",
                        "max_tokens": 200000,
                        "context_window_max_chars": 1000000,
                        "context_window_min_chars": 1000000,
                        "context_window_overlap_chars": 1000000,
                    }
                ),
                encoding="utf-8",
            )

            settings = LLMSettingsManager(path).load()

        self.assertEqual(settings.max_tokens, 32768)
        self.assertEqual(settings.context_window_max_chars, LLM_CONTEXT_MAX_CHARS_LIMIT)
        self.assertEqual(settings.context_window_min_chars, LLM_CONTEXT_MAX_CHARS_LIMIT)
        self.assertEqual(settings.context_window_overlap_chars, LLM_CONTEXT_MAX_CHARS_LIMIT - 1000)


if __name__ == "__main__":
    unittest.main()
