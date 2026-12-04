"""Conservative preprocessing used before model inference."""

import re
from pathlib import Path
from typing import Callable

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
    """Create sliding sentence windows, matching the paper's trigram unit."""
    cleaned = [normalize_text(sentence) for sentence in sentences]
    cleaned = [sentence for sentence in cleaned if sentence]
    if len(cleaned) < window_size:
        return []
    return [" ".join(cleaned[i : i + window_size]) for i in range(len(cleaned) - window_size + 1)]


def split_sentences(text: str, splitter: Callable[[str], list[str]] | None = None) -> list[str]:
    """Split text into sentences using Stanza when available, with a safe fallback."""
    text = normalize_text(text)
    if not text:
        return []
    if splitter is not None:
        return splitter(text)
    try:
        import stanza

        pipeline = stanza.Pipeline("en", processors="tokenize", tokenize_no_ssplit=False, verbose=False)
        return [sentence.text for sentence in pipeline(text).sentences]
    except Exception:
        return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def build_trigram_table(
    frame: pd.DataFrame,
    *,
    id_column: str,
    text_column: str,
    metadata_columns: list[str] | None = None,
    splitter: Callable[[str], list[str]] | None = None,
) -> pd.DataFrame:
    """Turn document rows into sliding three-sentence inference units."""
    metadata_columns = metadata_columns or []
    records: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        doc_id = row[id_column]
        sentences = split_sentences(row[text_column], splitter=splitter)
        for start, trigram in enumerate(three_sentence_windows(sentences)):
            record = {
                "document_id": doc_id,
                "trigram_id": f"{doc_id}__{start:05d}",
                "sentence_start": start,
                "sentence_end": start + 2,
                "text": trigram,
            }
            for column in metadata_columns:
                record[column] = row[column]
            records.append(record)
    return pd.DataFrame.from_records(records)
