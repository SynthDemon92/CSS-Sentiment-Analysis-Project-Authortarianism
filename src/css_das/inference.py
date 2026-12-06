"""Inference using the authors' released SimpleTransformers checkpoint."""

from pathlib import Path

import pandas as pd


def predict_trigrams(
    frame: pd.DataFrame,
    *,
    model_name: str = "mmochtak/authdetect",
    text_column: str = "text",
    batch_size: int = 32,
    use_cuda: bool = True,
    model_cache_dir: str | Path | None = None,
    chunk_size: int | None = None,
    checkpoint_dir: str | Path | None = None,
    checkpoint_prefix: str = "predictions",
) -> pd.DataFrame:
    """Return predictions, optionally checkpointing resumable inference chunks."""
    from simpletransformers.classification import ClassificationModel

    args = {
        "silent": True,
        "use_multiprocessing": False,
        "use_multiprocessing_for_evaluation": False,
        "eval_batch_size": batch_size,
        "regression": True,
    }
    if model_cache_dir is not None:
        args["cache_dir"] = str(model_cache_dir)
    model = ClassificationModel("roberta", model_name, num_labels=1, use_cuda=use_cuda, args=args)
    frame = frame.reset_index(drop=True)
    chunk_size = chunk_size or len(frame)
    checkpoint_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if checkpoint_path is not None:
        checkpoint_path.mkdir(parents=True, exist_ok=True)

    chunks: list[pd.DataFrame] = []
    total = len(frame)
    for chunk_number, start in enumerate(range(0, total, chunk_size)):
        stop = min(start + chunk_size, total)
        target = checkpoint_path / f"{checkpoint_prefix}_{chunk_number:05d}.parquet" if checkpoint_path else None
        if target is not None and target.exists():
            result = pd.read_parquet(target)
            print(f"reused chunk {chunk_number + 1} ({stop:,}/{total:,} rows): {target}", flush=True)
        else:
            part = frame.iloc[start:stop].copy()
            _, raw_predictions = model.predict(part[text_column].fillna("").tolist())
            result = part
            result["predicted_edi"] = pd.Series(raw_predictions, index=part.index).astype(float)
            result["predicted_discourse"] = (result["predicted_edi"] < 0.5).map(
                {True: "authoritarian", False: "democratic"}
            )
            if target is not None:
                result.to_parquet(target, index=False)
            print(f"completed chunk {chunk_number + 1} ({stop:,}/{total:,} rows)", flush=True)
        chunks.append(result)
    return pd.concat(chunks, ignore_index=True)
