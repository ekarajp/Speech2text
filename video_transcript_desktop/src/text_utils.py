"""Text normalization helpers."""

from __future__ import annotations


_DIGIT_TRANSLATION_TABLE = str.maketrans(
    {
        "๐": "0",
        "๑": "1",
        "๒": "2",
        "๓": "3",
        "๔": "4",
        "๕": "5",
        "๖": "6",
        "๗": "7",
        "๘": "8",
        "๙": "9",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
    }
)


def normalize_digits(text: str) -> str:
    """Convert Thai and Arabic-Indic digit characters to ASCII digits."""
    return text.translate(_DIGIT_TRANSLATION_TABLE)
