#!/usr/bin/env python3
"""Convert the authors' released RDS evaluation tables to project Parquet files."""
from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
import pyreadr

MEMBERS = {
    "ms": "data/PRO_Maerz_Schneider-Processed_political_speeches_stri.RDS",
    "iac": "data/PRO_IAC-Processed_political_speeches_stri.RDS",
}


def load_release(archive: Path, corpus: str, nrows: int | None = None) -> pd.DataFrame:
    with zipfile.ZipFile(archive) as bundle, tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "evaluation.RDS"
        with bundle.open(MEMBERS[corpus]) as zipped, source.open("wb") as target:
            target.write(zipped.read())
        frame = next(iter(pyreadr.read_r(str(source), encoding="latin1").values()))
    if nrows is not None:
        frame = frame.head(nrows)
    required = {"doc_id", "sent_trigram", "authtag", "v2x_polyarchy", "country", "year"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"Released {corpus} table is missing columns: {sorted(missing)}")
    if corpus == "ms":
        counts = frame.groupby("doc_id")["sent_trigram"].transform("size")
        frame = frame[(counts >= 5) & ~frame["country"].isin(["Poland", "Turkey"])].copy()
    result = frame.rename(
        columns={
            "doc_id": "document_id",
            "sent_trigram": "text",
            "v2x_polyarchy": "observed_edi",
        }
    )
    result["observed_class"] = result["authtag"].map(
        {1: "authoritarian", 0: "democratic"}
    )
    keep = ["document_id", "text", "country", "year", "observed_class", "observed_edi"]
    if corpus == "ms" and "speaker" in result:
        keep.append("speaker")
    return result[keep].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--corpus", choices=sorted(MEMBERS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nrows", type=int, help="Read only this many trigram rows for a smoke test")
    args = parser.parse_args()
    result = load_release(args.archive, args.corpus, args.nrows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f"wrote {len(result):,} rows to {args.output}")


if __name__ == "__main__":
    main()
