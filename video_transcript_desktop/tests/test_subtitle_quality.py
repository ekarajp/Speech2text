import unittest

from src.models import TranscriptSegment
from src.subtitle_quality import clamp_segments_to_duration, normalize_subtitle_segments, wrap_subtitle_text


class SubtitleTimingTests(unittest.TestCase):
    def test_short_cues_keep_original_start_times_without_cumulative_drift(self) -> None:
        segments = [
            TranscriptSegment(1, 0.0, 0.20, "one"),
            TranscriptSegment(2, 0.30, 0.50, "two"),
            TranscriptSegment(3, 0.60, 0.80, "three"),
            TranscriptSegment(4, 0.90, 1.10, "four"),
        ]

        normalized = normalize_subtitle_segments(segments)

        self.assertEqual([segment.start_seconds for segment in normalized], [0.0, 0.3, 0.6, 0.9])
        for current, next_segment in zip(normalized, normalized[1:]):
            self.assertLessEqual(current.end_seconds, next_segment.start_seconds)

    def test_overlapping_cues_shorten_previous_end_instead_of_delaying_next_start(self) -> None:
        segments = [
            TranscriptSegment(1, 0.00, 1.20, "first"),
            TranscriptSegment(2, 1.00, 1.60, "second"),
        ]

        normalized = normalize_subtitle_segments(segments)

        self.assertEqual(normalized[0].start_seconds, 0.0)
        self.assertEqual(normalized[1].start_seconds, 1.0)
        self.assertLessEqual(normalized[0].end_seconds, normalized[1].start_seconds)

    def test_split_long_segment_stays_inside_original_time_span(self) -> None:
        long_text = " ".join(f"word{index}" for index in range(30))
        segments = [TranscriptSegment(1, 10.0, 18.0, long_text)]

        normalized = normalize_subtitle_segments(segments)

        self.assertGreater(len(normalized), 1)
        self.assertEqual(normalized[0].start_seconds, 10.0)
        self.assertEqual(normalized[-1].end_seconds, 18.0)

    def test_long_thai_segment_remains_one_timed_cue(self) -> None:
        thai_text = (
            "\u0e19\u0e35\u0e48\u0e04\u0e37\u0e2d\u0e1b\u0e23\u0e30\u0e42\u0e22\u0e04"
            "\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22\u0e17\u0e35\u0e48\u0e22\u0e32\u0e27"
            "\u0e41\u0e15\u0e48\u0e22\u0e31\u0e07\u0e04\u0e27\u0e23\u0e2d\u0e22\u0e39\u0e48"
            "\u0e40\u0e1b\u0e47\u0e19\u0e04\u0e34\u0e27\u0e40\u0e14\u0e35\u0e22\u0e27"
        )
        segments = [TranscriptSegment(1, 2.0, 9.0, thai_text)]

        normalized = normalize_subtitle_segments(segments)

        self.assertEqual(len(normalized), 1)
        self.assertEqual(normalized[0].text, thai_text)
        self.assertEqual(normalized[0].start_seconds, 2.0)
        self.assertEqual(normalized[0].end_seconds, 9.0)

    def test_mixed_thai_with_spaces_and_numbers_remains_one_timed_cue(self) -> None:
        text = (
            "\u0e40\u0e02\u0e32\u0e01\u0e47\u0e08\u0e30\u0e40\u0e2b\u0e47\u0e19\u0e42\u0e25\u0e01"
            "\u0e40\u0e21\u0e37\u0e48\u0e2d 1,000 "
            "\u0e1b\u0e35\u0e01\u0e48\u0e2d\u0e19\u0e43\u0e19\u0e08\u0e31\u0e01\u0e23\u0e27\u0e32\u0e25"
            "\u0e19\u0e35\u0e49\u0e01\u0e32\u0e23\u0e21\u0e2d\u0e07\u0e44\u0e01\u0e25"
            "\u0e01\u0e47\u0e40\u0e17\u0e48\u0e32\u0e01\u0e31\u0e1a\u0e01\u0e32\u0e23\u0e21\u0e2d\u0e07"
            "\u0e22\u0e49\u0e2d\u0e19\u0e40\u0e27\u0e25\u0e32"
        )
        segments = [TranscriptSegment(1, 30.0, 38.0, text)]

        normalized = normalize_subtitle_segments(segments)

        self.assertEqual(len(normalized), 1)
        self.assertEqual(normalized[0].text, text)
        self.assertEqual(normalized[0].start_seconds, 30.0)
        self.assertEqual(normalized[0].end_seconds, 38.0)

    def test_clamp_segments_to_media_duration(self) -> None:
        segments = [
            TranscriptSegment(1, 0.0, 2.0, "first"),
            TranscriptSegment(2, 8.0, 12.5, "tail"),
            TranscriptSegment(3, 12.5, 13.0, "outside"),
        ]

        clamped = clamp_segments_to_duration(segments, 10.0)

        self.assertEqual(len(clamped), 2)
        self.assertEqual(clamped[0].start_seconds, 0.0)
        self.assertEqual(clamped[0].end_seconds, 2.0)
        self.assertEqual(clamped[1].segment_id, 2)
        self.assertEqual(clamped[1].start_seconds, 8.0)
        self.assertEqual(clamped[1].end_seconds, 10.0)

    def test_thai_wrap_does_not_insert_visual_line_breaks(self) -> None:
        thai_text = (
            "\u0e19\u0e35\u0e48\u0e04\u0e37\u0e2d\u0e1b\u0e23\u0e30\u0e42\u0e22\u0e04"
            "\u0e20\u0e32\u0e29\u0e32\u0e44\u0e17\u0e22\u0e22\u0e32\u0e27\u0e46 "
            "\u0e17\u0e35\u0e48\u0e04\u0e27\u0e23\u0e2d\u0e2d\u0e01\u0e40\u0e1b\u0e47\u0e19"
            "\u0e1b\u0e23\u0e30\u0e42\u0e22\u0e04\u0e40\u0e14\u0e35\u0e22\u0e27"
        )

        self.assertEqual(wrap_subtitle_text(thai_text), thai_text)


if __name__ == "__main__":
    unittest.main()
