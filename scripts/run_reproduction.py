#!/usr/bin/env python3
"""Run the proposal reproduction with an explicit opt-in for full inference."""
from __future__ import annotations

import argparse
from pathlib import Path

from prepare_reproduction import load_release

from css_das.aggregation import aggregate_country_year, aggregate_documents
from css_das.evaluation import (
    classification_metrics,
    edi_metrics,
    leader_misclassification,
    save_metrics,
)
from css_das.inference import predict_trigrams


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/reproduction"))
    parser.add_argument("--smoke-rows", type=int, help="Prepare only this many rows for a safe smoke test")
    parser.add_argument("--run-inference", action="store_true", help="Run inference; with --smoke-rows this is a tiny smoke test")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=20000)
    parser.add_argument("--corpus", choices=["ms", "iac", "both"], default="both")
    args = parser.parse_args()

    if args.run_inference and args.smoke_rows:
        print(f"SMOKE INFERENCE ENABLED: processing only {args.smoke_rows} rows per corpus.")
    elif args.run_inference:
        print("FULL INFERENCE ENABLED: this may process millions of trigrams and take substantial time.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    corpora = ("ms", "iac") if args.corpus == "both" else (args.corpus,)
    for corpus in corpora:
        prepared = load_release(args.archive, corpus, args.smoke_rows)
        prepared_path = args.output_dir / f"{corpus}_prepared.parquet"
        prepared.to_parquet(prepared_path, index=False)
        print(f"{corpus}: prepared {len(prepared):,} rows -> {prepared_path}")
        if not args.run_inference:
            continue

        predicted = predict_trigrams(
            prepared,
            batch_size=args.batch_size,
            use_cuda=not args.cpu,
            chunk_size=args.chunk_size,
            checkpoint_dir=args.output_dir / "checkpoints",
            checkpoint_prefix=f"{corpus}_predictions",
        )
        predictions_path = args.output_dir / f"{corpus}_predictions.parquet"
        predicted.to_parquet(predictions_path, index=False)
        documents = aggregate_documents(predicted)
        # The paper averages document scores within country-year, rather than
        # weighting long speeches by their number of trigrams.
        country_year = aggregate_country_year(documents)
        documents.to_parquet(args.output_dir / f"{corpus}_documents.parquet", index=False)
        country_year.to_parquet(args.output_dir / f"{corpus}_country_year.parquet", index=False)
        save_metrics(
            classification_metrics(documents, "observed_class", "predicted_class"),
            args.output_dir / f"{corpus}_classification_metrics.json",
        )
        save_metrics(
            edi_metrics(country_year, "observed_edi", "predicted_edi"),
            args.output_dir / f"{corpus}_edi_metrics.json",
        )
        if corpus == "ms":
            save_metrics(
                leader_misclassification(documents),
                args.output_dir / "ms_leader_misclassification.json",
            )
        print(f"{corpus}: predictions and metrics written to {args.output_dir}")


if __name__ == "__main__":
    main()
