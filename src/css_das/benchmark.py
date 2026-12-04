"""Small-batch runtime benchmark for hardware planning."""

import time

import pandas as pd

from .inference import predict_trigrams


def benchmark(frame: pd.DataFrame, *, batch_size: int = 32, use_cuda: bool = True, model_name: str = "mmochtak/authdetect") -> dict[str, float]:
    """Run inference on a bounded sample and report throughput."""
    sample = frame.head(min(len(frame), 100)).copy()
    started = time.perf_counter()
    predict_trigrams(sample, model_name=model_name, batch_size=batch_size, use_cuda=use_cuda)
    elapsed = time.perf_counter() - started
    return {"sample_size": float(len(sample)), "elapsed_seconds": elapsed, "rows_per_second": len(sample) / elapsed if elapsed else float("inf")}
