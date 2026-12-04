"""Metrics and tables for the five selected reproduction results."""

from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def classification_metrics(frame: pd.DataFrame, observed_column: str, predicted_column: str) -> dict[str, object]:
    """Return confusion matrix and standard classification metrics."""
    observed = frame[observed_column].astype(str)
    predicted = frame[predicted_column].astype(str)
    labels = ["democratic", "authoritarian"]
    report = classification_report(observed, predicted, labels=labels, output_dict=True, zero_division=0)
    return {
        "accuracy": accuracy_score(observed, predicted),
        "macro_f1": report["macro avg"]["f1-score"],
        "precision": report["macro avg"]["precision"],
        "recall": report["macro avg"]["recall"],
        "confusion_matrix": confusion_matrix(observed, predicted, labels=labels).tolist(),
        "labels": labels,
    }


def edi_metrics(frame: pd.DataFrame, observed_column: str, predicted_column: str) -> dict[str, float]:
    """Return Spearman rho, standard error, and adjusted R-squared."""
    clean = frame[[observed_column, predicted_column]].dropna()
    n = len(clean)
    rho, p_value = spearmanr(clean[observed_column], clean[predicted_column])
    residuals = clean[observed_column] - clean[predicted_column]
    ss_res = float((residuals**2).sum())
    ss_tot = float(((clean[observed_column] - clean[observed_column].mean()) ** 2).sum())
    r_squared = 1 - ss_res / ss_tot if ss_tot else float("nan")
    adjusted_r_squared = 1 - (1 - r_squared) * (n - 1) / (n - 2) if n > 2 else float("nan")
    return {
        "n": float(n),
        "spearman_rho": float(rho),
        "p_value": float(p_value),
        "standard_error": float(residuals.std(ddof=1)),
        "adjusted_r_squared": float(adjusted_r_squared),
    }


def save_metrics(metrics: dict[str, object], path: str | Path) -> None:
    """Persist one metric result as JSON."""
    import json

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(metrics, indent=2, default=float) + "\n", encoding="utf-8")
