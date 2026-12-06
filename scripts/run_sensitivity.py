"""Threshold sensitivity check using saved trigram predictions."""
from pathlib import Path
import json
import pandas as pd
from css_das.evaluation import classification_metrics

ROOT = Path(__file__).resolve().parents[1]
thresholds = [0.40, 0.50, 0.60]
specs = {
    "ms": ROOT / "results/reproduction_corrected/ms_predictions.parquet",
    "iac": ROOT / "results/reproduction_final/iac_predictions.parquet",
}

rows = []
for corpus, path in specs.items():
    predictions = pd.read_parquet(path)
    for threshold in thresholds:
        document = (
            predictions.assign(is_authoritarian=predictions["predicted_edi"] < threshold)
            .groupby("document_id", as_index=False)
            .agg(
                authoritarian_trigram_proportion=("is_authoritarian", "mean"),
                observed_class=("observed_class", "first"),
            )
        )
        document["predicted_class"] = (
            document["authoritarian_trigram_proportion"] >= 0.5
        ).map({True: "authoritarian", False: "democratic"})
        metrics = classification_metrics(document, "observed_class", "predicted_class")
        rows.append({
            "corpus": corpus,
            "threshold": threshold,
            **{key: metrics[key] for key in ["accuracy", "macro_f1", "precision", "recall"]},
            "n_labeled_documents": int(document["observed_class"].notna().sum()),
        })

output = ROOT / "results/sensitivity_thresholds.json"
output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
print(pd.DataFrame(rows).to_string(index=False))
print(f"saved {output}")
