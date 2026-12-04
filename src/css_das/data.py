"""Data discovery and loading helpers."""

from pathlib import Path
from typing import Iterable

import pandas as pd


SUPPORTED_SUFFIXES = {".csv", ".parquet", ".json", ".jsonl", ".tsv", ".xlsx"}


def list_data_files(directory: Path) -> list[Path]:
    """Return supported data files below *directory*, sorted by path."""
    return sorted(
        path for path in directory.rglob("*") if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def load_table(path: Path, *, nrows: int | None = None) -> pd.DataFrame:
    """Load a tabular file using its suffix."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, nrows=nrows)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t", nrows=nrows)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".json":
        return pd.read_json(path, nrows=nrows)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True, nrows=nrows)
    if suffix == ".xlsx":
        return pd.read_excel(path, nrows=nrows)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def find_text_column(columns: Iterable[str]) -> str | None:
    """Guess a likely speech/text column without modifying the data."""
    candidates = ("text", "speech", "content", "document", "sentence")
    normalized = {str(column).lower(): str(column) for column in columns}
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    return None
