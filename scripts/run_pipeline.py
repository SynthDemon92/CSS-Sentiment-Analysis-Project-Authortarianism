#!/usr/bin/env python3
"""Command-line stages for the full reproduction pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from css_das.aggregation import aggregate_country_year, aggregate_documents
from css_das.benchmark import benchmark
from css_das.data import load_table
from css_das.evaluation import classification_metrics, edi_metrics, save_metrics
from css_das.inference import predict_trigrams
from css_das.preprocessing import build_trigram_table


def read_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--input", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("--id-column", default="document_id")
    prep.add_argument("--text-column", default="text")
    prep.add_argument("--metadata-columns", nargs="*", default=[])
    inf = sub.add_parser("infer")
    inf.add_argument("--input", type=Path, required=True)
    inf.add_argument("--output", type=Path, required=True)
    inf.add_argument("--model", default="mmochtak/authdetect")
    inf.add_argument("--batch-size", type=int, default=32)
    inf.add_argument("--cpu", action="store_true")
    agg = sub.add_parser("aggregate")
    agg.add_argument("--input", type=Path, required=True)
    agg.add_argument("--documents-output", type=Path, required=True)
    agg.add_argument("--country-year-output", type=Path)
    agg.add_argument("--country-column", default="country")
    agg.add_argument("--year-column", default="year")
    bench = sub.add_parser("benchmark")
    bench.add_argument("--input", type=Path, required=True)
    bench.add_argument("--model", default="mmochtak/authdetect")
    bench.add_argument("--batch-size", type=int, default=32)
    bench.add_argument("--cpu", action="store_true")
    ev = sub.add_parser("evaluate-classification")
    ev.add_argument("--input", type=Path, required=True)
    ev.add_argument("--observed-column", required=True)
    ev.add_argument("--predicted-column", default="predicted_class")
    ev.add_argument("--output", type=Path, required=True)
    edi = sub.add_parser("evaluate-edi")
    edi.add_argument("--input", type=Path, required=True)
    edi.add_argument("--observed-column", required=True)
    edi.add_argument("--predicted-column", default="predicted_edi")
    edi.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = read_args()
    if args.command == "prepare":
        frame = load_table(args.input)
        result = build_trigram_table(frame, id_column=args.id_column, text_column=args.text_column, metadata_columns=args.metadata_columns)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.output, index=False)
    elif args.command == "infer":
        result = predict_trigrams(load_table(args.input), model_name=args.model, batch_size=args.batch_size, use_cuda=not args.cpu)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(args.output, index=False)
    elif args.command == "aggregate":
        frame = load_table(args.input)
        aggregate_documents(frame).to_parquet(args.documents_output, index=False)
        if args.country_year_output:
            aggregate_country_year(frame, args.country_column, args.year_column).to_parquet(args.country_year_output, index=False)
    elif args.command == "benchmark":
        print(json.dumps(benchmark(load_table(args.input), batch_size=args.batch_size, use_cuda=not args.cpu, model_name=args.model), indent=2))
    elif args.command == "evaluate-classification":
        save_metrics(classification_metrics(load_table(args.input), args.observed_column, args.predicted_column), args.output)
    elif args.command == "evaluate-edi":
        save_metrics(edi_metrics(load_table(args.input), args.observed_column, args.predicted_column), args.output)


if __name__ == "__main__":
    main()
