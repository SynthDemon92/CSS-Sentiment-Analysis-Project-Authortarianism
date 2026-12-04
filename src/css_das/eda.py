"""Small, reusable EDA summaries."""

import pandas as pd


def missingness_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Return missing counts and percentages by column."""
    return (
        pd.DataFrame({"missing_n": frame.isna().sum(), "missing_pct": frame.isna().mean().mul(100)})
        .sort_values("missing_pct", ascending=False)
    )


def numeric_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return descriptive statistics for numeric columns."""
    numeric = frame.select_dtypes(include="number")
    return numeric.describe().T if not numeric.empty else pd.DataFrame()
