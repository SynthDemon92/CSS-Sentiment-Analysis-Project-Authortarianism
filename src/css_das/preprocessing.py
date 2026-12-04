"""Conservative preprocessing used before model inference."""

import re

import pandas as pd


WHITESPACE = re.compile(r"\s+")


def normalize_text(value: object) -> str:
    """Normalize whitespace while preserving words and punctuation."""
    if pd.isna(value):
        return ""
    return WHITESPACE.sub(" ", str(value)).strip()


def add_normalized_text(frame: pd.DataFrame, text_column: str, output_column: str = "text_normalized") -> pd.DataFrame:
    """Return a copy with a normalized text column."""
    result = frame.copy()
    result[output_column] = result[text_column].map(normalize_text)
    return result


def three_sentence_windows(sentences: list[str], window_size: int = 3) -> list[str]:
    """Create non-overlapping windows, matching the project's three-sentence unit."""
    cleaned = [normalize_text(sentence) for sentence in sentences]
    cleaned = [sentence for sentence in cleaned if sentence]
    return [" ".join(cleaned[i : i + window_size]) for i in range(0, len(cleaned), window_size)]
