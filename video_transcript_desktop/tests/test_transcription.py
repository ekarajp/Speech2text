import unittest
from types import SimpleNamespace

from src.models import AppSettings, TranscriptSegment
from src.transcription import (
    _build_segments,
    _merge_thai_sentence_segments,
    _retry_result_is_better,
    _should_retry_without_vad,
    _transcribe_once,
    _vad_parameters,
)


class TranscriptionRetryTests(unittest.TestCase):
    def test_transcribe_once_uses_segment_timestamps_in_production(self) -> None:
        class FakeModel:
            def __init__(self) -> None:
                self.kwargs = None

            def transcribe(self, audio_path: str, **kwargs):
                self.kwargs = kwargs
                return (
                    [SimpleNamespace(start=0.0, end=2.0, text="hello", words=[])],
                    SimpleNamespace(language="en", duration=2.0),
                )

        model = FakeModel()
        segments, detected_language, duration = _transcribe_once(
            model=model,
            audio_path=__file__,
            settings=AppSettings(vad_filter=False),
            vad_filter=False,
            progress=lambda value, message: None,
            check_canceled=lambda: None,
            progress_offset=0,
            progress_span=100,
            progress_label="Testing",
        )

        self.assertFalse(model.kwargs["word_timestamps"])
        self.assertFalse(model.kwargs["condition_on_previous_text"])
        self.assertEqual(detected_language, "en")
        self.assertEqual(duration, 2.0)
        self.assertEqual(segments[0].start_seconds, 0.0)
        self.assertEqual(segments[0].end_seconds, 2.0)

    def test_merge_thai_segments_until_sentence_end_marker(self) -> None:
        segments = [
            TranscriptSegment(1, 0.0, 2.0, "\u0e19\u0e35\u0e48\u0e04\u0e37\u0e2d\u0e1a\u0e23\u0e34\u0e29\u0e31\u0e17"),
            TranscriptSegment(2, 2.1, 4.0, "\u0e17\u0e35\u0e48\u0e1e\u0e22\u0e32\u0e22\u0e32\u0e21\u0e17\u0e33"),
            TranscriptSegment(3, 4.1, 6.0, "\u0e2a\u0e34\u0e48\u0e07\u0e17\u0e35\u0e48\u0e22\u0e32\u0e01\u0e04\u0e23\u0e31\u0e1a"),
        ]

        merged = _merge_thai_sentence_segments(segments)

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].start_seconds, 0.0)
        self.assertEqual(merged[0].end_seconds, 6.0)
        self.assertIn("\u0e17\u0e35\u0e48\u0e1e\u0e22\u0e32\u0e22\u0e32\u0e21", merged[0].text)

    def test_merge_thai_segments_does_not_merge_after_clear_sentence_end(self) -> None:
        segments = [
            TranscriptSegment(1, 0.0, 2.0, "\u0e08\u0e1a\u0e1b\u0e23\u0e30\u0e42\u0e22\u0e04\u0e41\u0e23\u0e01\u0e04\u0e23\u0e31\u0e1a"),
            TranscriptSegment(2, 2.1, 4.0, "\u0e19\u0e35\u0e48\u0e04\u0e37\u0e2d\u0e1b\u0e23\u0e30\u0e42\u0e22\u0e04\u0e17\u0e35\u0e48\u0e2a\u0e2d\u0e07\u0e04\u0e23\u0e31\u0e1a"),
        ]

        merged = _merge_thai_sentence_segments(segments)

        self.assertEqual(len(merged), 2)

    def test_merge_thai_segments_does_not_merge_across_large_gap(self) -> None:
        segments = [
            TranscriptSegment(1, 0.0, 2.0, "\u0e19\u0e35\u0e48\u0e04\u0e37\u0e2d\u0e1a\u0e23\u0e34\u0e29\u0e31\u0e17"),
            TranscriptSegment(2, 6.0, 8.0, "\u0e17\u0e35\u0e48\u0e1e\u0e22\u0e32\u0e22\u0e32\u0e21\u0e17\u0e33\u0e04\u0e23\u0e31\u0e1a"),
        ]

        merged = _merge_thai_sentence_segments(segments)

        self.assertEqual(len(merged), 2)

    def test_merge_thai_segments_allows_longer_gap_when_left_is_incomplete(self) -> None:
        segments = [
            TranscriptSegment(1, 0.0, 2.0, "\u0e41\u0e19\u0e27\u0e04\u0e34\u0e14\u0e19\u0e35\u0e49\u0e40\u0e23\u0e35\u0e22\u0e01\u0e27\u0e48\u0e32"),
            TranscriptSegment(2, 4.8, 6.0, "Brain Computer Interface"),
        ]

        merged = _merge_thai_sentence_segments(segments)

        self.assertEqual(len(merged), 1)
        self.assertIn("Brain Computer Interface", merged[0].text)

    def test_merge_thai_segments_breaks_before_new_sentence_prefix(self) -> None:
        segments = [
            TranscriptSegment(1, 0.0, 2.0, "\u0e1b\u0e23\u0e30\u0e40\u0e14\u0e47\u0e19\u0e19\u0e35\u0e49\u0e2d\u0e18\u0e34\u0e1a\u0e32\u0e22\u0e44\u0e14\u0e49"),
            TranscriptSegment(2, 2.2, 4.0, "\u0e15\u0e48\u0e2d\u0e21\u0e32\u0e04\u0e37\u0e2d\u0e2d\u0e35\u0e01\u0e40\u0e23\u0e37\u0e48\u0e2d\u0e07\u0e2b\u0e19\u0e36\u0e48\u0e07"),
        ]

        merged = _merge_thai_sentence_segments(segments)

        self.assertEqual(len(merged), 2)

    def test_build_segments_prefers_word_timestamps_for_cue_timing(self) -> None:
        whisper_segments = [
            SimpleNamespace(
                start=0.0,
                end=10.0,
                text="alpha beta gamma",
                words=[
                    SimpleNamespace(word=" alpha", start=1.0, end=1.4),
                    SimpleNamespace(word=" beta", start=2.0, end=2.4),
                    SimpleNamespace(word=" gamma", start=3.0, end=3.5),
                ],
            )
        ]

        segments = _build_segments(
            whisper_segments,
            duration=10.0,
            progress=lambda value, message: None,
            check_canceled=lambda: None,
            progress_offset=0,
            progress_span=100,
            progress_label="Testing",
        )

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].start_seconds, 1.0)
        self.assertEqual(segments[0].end_seconds, 3.5)
        self.assertEqual(segments[0].text, "alpha beta gamma")

    def test_build_segments_splits_long_word_timed_segment_by_word_times(self) -> None:
        words = [
            SimpleNamespace(word=f" word{index}", start=float(index), end=float(index) + 0.4)
            for index in range(20)
        ]
        whisper_segments = [SimpleNamespace(start=0.0, end=20.0, text=" ".join(word.word for word in words), words=words)]

        segments = _build_segments(
            whisper_segments,
            duration=20.0,
            progress=lambda value, message: None,
            check_canceled=lambda: None,
            progress_offset=0,
            progress_span=100,
            progress_label="Testing",
        )

        self.assertGreater(len(segments), 1)
        self.assertEqual(segments[0].start_seconds, 0.0)
        self.assertEqual(segments[-1].end_seconds, 19.4)
        for current, next_segment in zip(segments, segments[1:]):
            self.assertLessEqual(current.end_seconds, next_segment.start_seconds)

    def test_build_segments_keeps_thai_segment_text_as_one_cue(self) -> None:
        thai_text = "\u0e19\u0e35\u0e48\u0e04\u0e37\u0e2d\u0e1b\u0e23\u0e30\u0e42\u0e22\u0e04\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22\u0e17\u0e35\u0e48\u0e04\u0e27\u0e23\u0e2d\u0e22\u0e39\u0e48\u0e14\u0e49\u0e27\u0e22\u0e01\u0e31\u0e19"
        whisper_segments = [
            SimpleNamespace(
                start=0.0,
                end=6.0,
                text=thai_text,
                words=[
                    SimpleNamespace(word="\u0e19\u0e35\u0e48", start=0.4, end=0.8),
                    SimpleNamespace(word="\u0e04\u0e37\u0e2d", start=0.9, end=1.2),
                    SimpleNamespace(word="\u0e1b\u0e23\u0e30\u0e42\u0e22\u0e04", start=1.4, end=2.0),
                    SimpleNamespace(word="\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22", start=2.1, end=2.8),
                    SimpleNamespace(word="\u0e17\u0e35\u0e48\u0e04\u0e27\u0e23\u0e2d\u0e22\u0e39\u0e48\u0e14\u0e49\u0e27\u0e22\u0e01\u0e31\u0e19", start=3.0, end=4.4),
                ],
            )
        ]

        segments = _build_segments(
            whisper_segments,
            duration=6.0,
            progress=lambda value, message: None,
            check_canceled=lambda: None,
            progress_offset=0,
            progress_span=100,
            progress_label="Testing",
        )

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].text, thai_text)
        self.assertEqual(segments[0].start_seconds, 0.4)
        self.assertEqual(segments[0].end_seconds, 4.4)

    def test_build_segments_falls_back_to_segment_timestamps_without_words(self) -> None:
        whisper_segments = [SimpleNamespace(start=4.0, end=7.0, text="fallback text", words=[])]

        segments = _build_segments(
            whisper_segments,
            duration=10.0,
            progress=lambda value, message: None,
            check_canceled=lambda: None,
            progress_offset=0,
            progress_span=100,
            progress_label="Testing",
        )

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].start_seconds, 4.0)
        self.assertEqual(segments[0].end_seconds, 7.0)

    def test_vad_default_keeps_more_quiet_speech(self) -> None:
        parameters = _vad_parameters(AppSettings())

        self.assertEqual(parameters["threshold"], 0.35)
        self.assertEqual(parameters["speech_pad_ms"], 800)

    def test_low_vad_coverage_triggers_retry(self) -> None:
        segments = [
            TranscriptSegment(1, 0.0, 2.0, "short intro"),
            TranscriptSegment(2, 40.0, 42.0, "later line"),
        ]

        should_retry, reason = _should_retry_without_vad(segments, duration=60.0, settings=AppSettings())

        self.assertTrue(should_retry)
        self.assertIn("covered", reason)

    def test_large_untranscribed_gap_triggers_retry(self) -> None:
        segments = [
            TranscriptSegment(1, 0.0, 12.0, "opening section with enough duration"),
            TranscriptSegment(2, 36.0, 60.0, "ending section with enough duration"),
        ]

        should_retry, reason = _should_retry_without_vad(segments, duration=60.0, settings=AppSettings())

        self.assertTrue(should_retry)
        self.assertIn("gap", reason)

    def test_retry_result_wins_when_it_recovers_more_text(self) -> None:
        original = [TranscriptSegment(1, 0.0, 2.0, "short")]
        retry = [
            TranscriptSegment(1, 0.0, 2.0, "short"),
            TranscriptSegment(2, 2.0, 8.0, "this sentence was missing from the VAD pass"),
        ]

        self.assertTrue(_retry_result_is_better(original, retry, duration=10.0))


if __name__ == "__main__":
    unittest.main()
