"""Inference helpers for the fine-tuned BERT churn classifier."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence
import os

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "churn_model"
MODEL_PATH = MODEL_ROOT / "model.pth"
CONFIG_PATH = MODEL_ROOT / "config.json"
PREPROCESS_PATH = MODEL_ROOT / "preprocess.joblib"


def load_churn_text_bundle(input_features: Sequence[str]) -> dict[str, Any]:
    """Load the BERT classifier, tokenizer, threshold, and saved label mapping."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification

    missing = [path.name for path in (MODEL_PATH, CONFIG_PATH, PREPROCESS_PATH) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing churn model files: " + ", ".join(missing))

    preprocessor = joblib.load(PREPROCESS_PATH)
    tokenizer = preprocessor["tokenizer"]
    labels = {int(key): str(value) for key, value in preprocessor["labels"].items()}
    threshold = float(preprocessor["threshold"])
    max_length = int(preprocessor.get("max_len", 512))
    churn_index = next(
        (index for index, label in labels.items() if label.strip().casefold() in {"churn", "yes", "1"}),
        None,
    )
    if churn_index is None:
        raise ValueError("preprocess.joblib must map one output class to 'Churn'.")

    config = BertConfig.from_json_file(str(CONFIG_PATH))
    # The saved state dict contains BERT encoder weights and a two-class classifier head.
    config.architectures = ["BertForSequenceClassification"]
    config.num_labels = len(labels)
    config.id2label = labels
    config.label2id = {label: index for index, label in labels.items()}
    model = BertForSequenceClassification(config)
    state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        # Use a bounded number of CPU threads for batch workloads.
        torch.set_num_threads(max(1, min(24, os.cpu_count() or 1)))
    model.to(device)
    model.eval()

    return {
        "torch": torch,
        "model": model,
        "device": device,
        "tokenizer": tokenizer,
        "labels": labels,
        "churn_index": churn_index,
        "threshold": threshold,
        "max_length": max_length,
        "input_features": list(input_features),
    }


def _feature_texts(bundle: dict[str, Any], frame: pd.DataFrame) -> list[str]:
    features = bundle["input_features"]
    source_columns = {
        "_".join(str(column).strip().replace("\u00a0", " ").split()).casefold(): column
        for column in frame.columns
    }
    missing = [
        feature for feature in features
        if "_".join(str(feature).strip().replace("\u00a0", " ").split()).casefold() not in source_columns
    ]
    if missing:
        raise ValueError("CSV/input is missing required columns: " + ", ".join(missing))

    columns = [
        source_columns["_".join(str(feature).strip().replace("\u00a0", " ").split()).casefold()]
        for feature in features
    ]
    rows = frame.loc[:, columns].copy()
    rows.columns = features

    def render(value: Any) -> str:
        if pd.isna(value) or str(value).strip() == "":
            return "unknown"
        if isinstance(value, (float, np.floating)):
            return format(float(value), ".8g")
        return str(value).strip()

    return [
        " ".join(f"{feature}: {render(value)}" for feature, value in zip(features, row))
        for row in rows.itertuples(index=False, name=None)
    ]


def predict_churn_text_batch(
    bundle: dict[str, Any],
    frame: pd.DataFrame,
    progress_callback: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Return thresholded churn predictions and probabilities for a batch."""
    torch = bundle["torch"]
    device = bundle["device"]
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(24, os.cpu_count() or 1)))
    texts = _feature_texts(bundle, frame)
    churn_probabilities: list[float] = []
    batch_size = 32 if device.type == "cuda" else 16
    total_batches = (len(texts) + batch_size - 1) // batch_size
    progress_interval = max(1, total_batches // 100)
    with torch.inference_mode():
        for batch_index, start in enumerate(range(0, len(texts), batch_size), start=1):
            encoded = bundle["tokenizer"](
                texts[start : start + batch_size],
                max_length=bundle["max_length"],
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(device)
            logits = bundle["model"](**encoded).logits
            probabilities = torch.softmax(logits, dim=1)[:, bundle["churn_index"]]
            churn_probabilities.extend(probabilities.cpu().numpy().astype(float).tolist())
            if progress_callback and (batch_index % progress_interval == 0 or batch_index == total_batches):
                progress_callback(batch_index, total_batches)

    churn_probability = np.asarray(churn_probabilities, dtype="float64")
    threshold = bundle["threshold"]
    predictions = (churn_probability >= threshold).astype("int64")
    return pd.DataFrame(
        {
            "Prediction": predictions,
            "Decision": np.where(predictions == 1, "Churn", "Not churn"),
            "Churn probability": churn_probability,
            "Not churn probability": 1.0 - churn_probability,
            "Decision threshold": threshold,
        },
        index=frame.index,
    )

