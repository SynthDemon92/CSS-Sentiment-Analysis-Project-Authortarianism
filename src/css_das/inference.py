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
) -> pd.DataFrame:
    """Return input trigrams with the model's continuous EDI predictions."""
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
    _, raw_predictions = model.predict(frame[text_column].fillna("").tolist())
    predictions = pd.Series(raw_predictions).astype(float)
    result = frame.reset_index(drop=True).copy()
    result["predicted_edi"] = predictions
    result["predicted_discourse"] = (result["predicted_edi"] < 0.5).map(
        {True: "authoritarian", False: "democratic"}
    )
    return result
