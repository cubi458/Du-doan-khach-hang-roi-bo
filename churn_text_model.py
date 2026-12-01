"""Inference helpers for the fine-tuned BERT churn classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence
import os

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "BERT"
MODEL_PATH = MODEL_ROOT / "model.pth"
CONFIG_PATH = MODEL_ROOT / "config.json"
PREPROCESS_PATH = MODEL_ROOT / "preprocess.joblib"
INPUT_METADATA_PATH = ROOT / "Logreg_n_SVM" / "model_metadata.json"


def load_churn_text_bundle(input_features: Sequence[str]) -> dict[str, Any]:
    """Load the BERT classifier, tokenizer, threshold, and saved label mapping."""
    import torch
    from transformers import BertConfig, BertForSequenceClassification

    missing = [path.name for path in (MODEL_PATH, CONFIG_PATH, PREPROCESS_PATH) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing churn model files: " + ", ".join(missing))

    preprocessor = joblib.load(PREPROCESS_PATH)
    with INPUT_METADATA_PATH.open(encoding="utf-8") as file:
        input_metadata = json.load(file)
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
        "categorical_options": input_metadata.get("categorical_options", {}),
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

    # Decode ordinal category codes when a model-ready CSV is uploaded. The
    # training notebook was fitted on the corresponding readable category text.
    category_options = bundle.get("categorical_options", {})
    for feature, choices in category_options.items():
        if feature not in rows:
            continue
        converted = []
        for value in rows[feature]:
            if pd.isna(value) or str(value).strip() == "":
                converted.append(np.nan)
                continue
            label = str(value).strip()
            matched = next((choice for choice in choices if str(choice).casefold() == label.casefold()), None)
            if matched is None:
                code = pd.to_numeric(pd.Series([label]), errors="coerce").iloc[0]
                if pd.notna(code) and float(code).is_integer() and 0 <= int(code) < len(choices):
                    matched = choices[int(code)]
            converted.append(str(matched) if matched is not None else label)
        rows[feature] = converted

    def value_of(row: pd.Series, name: str, default: Any = "") -> Any:
        value = row.get(name, default)
        return default if pd.isna(value) or str(value).strip() == "" else value

    def is_yes(value: Any) -> bool:
        return str(value).strip().casefold() in {"yes", "1", "true"}

    def number(row: pd.Series, name: str, default: float = 0.0) -> float:
        value = pd.to_numeric(pd.Series([value_of(row, name, default)]), errors="coerce").iloc[0]
        return float(default if pd.isna(value) else value)

    texts = []
    for _, row in rows.iterrows():
        gender = str(value_of(row, "Gender", "unknown")).strip().lower()
        senior = "is a senior citizen" if is_yes(value_of(row, "Senior Citizen", "No")) else "is not a senior citizen"
        partner = "has a partner" if is_yes(value_of(row, "Partner", "No")) else "does not have a partner"
        dependents = "has dependents" if is_yes(value_of(row, "Dependents", "No")) else "does not have dependents"

        tenure = int(number(row, "Tenure Months"))
        phone = "has phone service" if is_yes(value_of(row, "Phone Service", "No")) else "does not have phone service"
        multiple_lines = "with multiple lines" if is_yes(value_of(row, "Multiple Lines", "No")) else ""

        internet = str(value_of(row, "Internet Service", "No")).strip()
        if internet.casefold() != "no":
            internet_desc = f"uses {internet} internet service"
            addons = []
            for column, phrase in (
                ("Online Security", "online security"),
                ("Online Backup", "online backup"),
                ("Device Protection", "device protection"),
                ("Tech Support", "tech support"),
                ("Streaming TV", "streaming TV"),
                ("Streaming Movies", "streaming movies"),
            ):
                if is_yes(value_of(row, column, "No")):
                    addons.append(phrase)
            if addons:
                internet_desc += " with " + ", ".join(addons[:-1]) + (
                    " and " + addons[-1] if len(addons) > 1 else addons[0]
                )
        else:
            internet_desc = "does not have internet service"

        contract = str(value_of(row, "Contract", "month-to-month")).strip().lower()
        paperless = "uses paperless billing" if is_yes(value_of(row, "Paperless Billing", "No")) else "does not use paperless billing"
        payment = str(value_of(row, "Payment Method", "unknown method")).strip().lower()

        monthly = number(row, "Monthly Charges")
        total = number(row, "Total Charges")
        charges_per_month = total / tenure if tenure > 0 else monthly
        monthly_ratio = monthly / charges_per_month if charges_per_month > 0 else 1.0

        # Match serialize_customer_v2 in customer-churn-BERT.ipynb.
        texts.append(
            f"This customer is a {gender} who {senior}, {partner}, and {dependents}. "
            f"The customer has been with the company for {tenure} months, {phone} {multiple_lines}, and {internet_desc}. "
            f"They are on a {contract} contract, {paperless}, and pay via {payment} with "
            f"monthly charges of ${round(monthly, 2)}, average charges per month of ${round(charges_per_month, 2)}, "
            f"ratio of monthly charges to average of {round(monthly_ratio, 2)}, "
            f"and accumulated total charges of ${round(total, 2)}."
        )

    return texts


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

