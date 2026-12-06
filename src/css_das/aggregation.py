"""Document and country-year aggregation rules."""

import pandas as pd


def aggregate_documents(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate each document's proportion of authoritarian trigrams."""
    metadata = {
        column: (column, "first")
        for column in ("country", "year", "speaker", "observed_class", "observed_edi")
        if column in predictions.columns
    }
    aggregations = {
        "predicted_edi": ("predicted_edi", "mean"),
        "authoritarian_trigram_proportion": ("is_authoritarian", "mean"),
        "trigram_count": ("predicted_edi", "size"),
        **metadata,
    }
    result = (
        predictions.assign(is_authoritarian=predictions["predicted_edi"] < 0.5)
        .groupby("document_id", as_index=False)
        .agg(**aggregations)
    )
    result["predicted_class"] = (result["authoritarian_trigram_proportion"] >= 0.5).map(
        {True: "authoritarian", False: "democratic"}
    )
    return result


def aggregate_country_year(predictions: pd.DataFrame, country_column: str = "country", year_column: str = "year") -> pd.DataFrame:
    """Aggregate continuous predictions by country and year."""
    required = {country_column, year_column}
    missing = required - set(predictions.columns)
    if missing:
        raise KeyError(f"Missing country-year columns: {sorted(missing)}")
    aggregations = {
        "predicted_edi": ("predicted_edi", "mean"),
        "trigram_count": ("predicted_edi", "size"),
    }
    if "observed_edi" in predictions.columns:
        aggregations["observed_edi"] = ("observed_edi", "mean")
    return predictions.groupby([country_column, year_column], as_index=False).agg(**aggregations)
