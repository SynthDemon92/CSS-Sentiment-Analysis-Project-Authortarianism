#!/usr/bin/env python3
"""Download the Zenodo replication archive into data/raw."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", default="16716456")
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with urlopen(f"https://zenodo.org/api/records/{args.record}") as response:
        record = json.load(response)
    for item in record["files"]:
        target = args.output / item["key"]
        print(f"Downloading {item['key']} -> {target}")
        with urlopen(item["links"]["self"]) as source:
            target.write_bytes(source.read())


if __name__ == "__main__":
    main()
