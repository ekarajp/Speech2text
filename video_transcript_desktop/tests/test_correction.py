import json
import unittest

from src.correction import CorrectionOptions, _extract_json, build_llm_suggestions
from src.llm_providers import BaseLLMProvider, LLMResponse
from src.llm_settings import LLMSettings
from src.models import TranscriptSegment


class FakeProvider(BaseLLMProvider):
    name = "fake"

    def __init__(self, response: dict) -> None:
        super().__init__(LLMSettings(enabled=True, api_key="test"))
        self.response = response
        self.prompts: list[str] = []

    def validate(self) -> None:
        return None

    def complete_json(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(text=json.dumps(self.response), raw=self.response)


class LLMSuggestionTests(unittest.TestCase):
    def test_extract_json_uses_final_suggestions_object_after_reasoning(self) -> None:
        response_text = (
            '<think>Example shape: {"suggestions": []}</think>\n'
            '{"suggestions": [{"segment_index": 1, "suggested_text": "fixed"}]}'
        )

        parsed = _extract_json(response_text)

        self.assertEqual(parsed["suggestions"][0]["suggested_text"], "fixed")

    def test_llm_reviews_unflagged_segments(self) -> None:
        provider = FakeProvider(
            {
                "suggestions": [
                    {
                        "segment_index": 1,
                        "suspected_phrase": "tokamac",
                        "replacement_phrase": "tokamak",
                        "reason": "technical term spelling",
                        "confidence": 0.95,
                    }
                ]
            }
        )
        segments = [
            TranscriptSegment(
                segment_id=1,
                start_seconds=0.0,
                end_seconds=2.0,
                text="This is a tokamac reactor.",
            )
        ]

        suggestions = build_llm_suggestions(segments, [], CorrectionOptions(use_llm=True), provider)

        self.assertEqual(len(provider.prompts), 1)
        self.assertIn("Review every segment", provider.prompts[0])
        self.assertIn("phonetic ASR", provider.prompts[0])
        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0].suggested_text, "This is a tokamak reactor.")

    def test_llm_parser_accepts_index_alias_and_corrected_text(self) -> None:
        provider = FakeProvider(
            {
                "suggestions": [
                    {
                        "index": "2",
                        "corrected_text": "A galaxy contains many stars.",
                        "reason": "spelling",
                        "confidence": "0.8",
                    }
                ]
            }
        )
        segments = [
            TranscriptSegment(segment_id=1, start_seconds=0.0, end_seconds=1.0, text="Intro."),
            TranscriptSegment(segment_id=2, start_seconds=1.0, end_seconds=2.0, text="A galexy contains many stars."),
        ]

        suggestions = build_llm_suggestions(segments, [], CorrectionOptions(use_llm=True), provider)

        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0].segment_index, 2)
        self.assertEqual(suggestions[0].suggested_text, "A galaxy contains many stars.")
        self.assertEqual(suggestions[0].confidence, 0.8)

    def test_original_text_is_not_treated_as_a_phrase_replacement(self) -> None:
        provider = FakeProvider(
            {
                "suggestions": [
                    {
                        "segment_index": 1,
                        "original_text": "This is a tokamac reactor.",
                        "replacement_phrase": "tokamak",
                        "reason": "incomplete phrase response",
                    }
                ]
            }
        )
        segments = [
            TranscriptSegment(
                segment_id=1,
                start_seconds=0.0,
                end_seconds=2.0,
                text="This is a tokamac reactor.",
            )
        ]

        suggestions = build_llm_suggestions(segments, [], CorrectionOptions(use_llm=True), provider)

        self.assertEqual(suggestions, [])


if __name__ == "__main__":
    unittest.main()
