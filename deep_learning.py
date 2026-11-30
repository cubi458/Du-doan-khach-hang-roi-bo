"""Inference helpers for the TabTransformer and bidirectional LSTM artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DL_ROOT = ROOT / "TabTrans_LSTM"
CAT_COLUMNS = [
    "Gender", "Senior Citizen", "Partner", "Dependents", "Phone Service",
    "Multiple Lines", "Internet Service", "Online Security", "Online Backup",
    "Device Protection", "Tech Support", "Streaming TV", "Streaming Movies",
    "Contract", "Paperless Billing", "Payment Method",
]
NUM_COLUMNS = ["Tenure Months", "Monthly Charges", "Total Charges"]


def _build_lstm(torch: Any, category_counts: list[int], config: dict[str, Any]):
    nn = torch.nn

    class TabularBiLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            params = config["models"]["Tabular_BiLSTM"]["hyperparameters"]
            embedding_dim = int(params["emb_dim"])
            hidden_dim = int(params["hidden_dim"])
            self.embeddings = nn.ModuleList(
                [nn.Embedding(count, embedding_dim) for count in category_counts]
            )
            self.num_projections = nn.ModuleList(
                [nn.Linear(1, embedding_dim) for _ in NUM_COLUMNS]
            )
            self.lstm = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                batch_first=True,
                bidirectional=True,
            )
            self.classifier = nn.Sequential(
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.ReLU(),
                nn.Dropout(float(params["dropout"])),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, categorical, continuous):
            tokens = [embedding(categorical[:, i]) for i, embedding in enumerate(self.embeddings)]
            tokens.extend(
                projection(continuous[:, i : i + 1])
                for i, projection in enumerate(self.num_projections)
            )
            sequence = torch.stack(tokens, dim=1)
            sequence_output, _ = self.lstm(sequence)
            average_pool = sequence_output.mean(dim=1)
            max_pool = sequence_output.max(dim=1).values
            pooled = torch.cat((average_pool, max_pool), dim=1)
            return self.classifier(pooled).squeeze(-1)

    return TabularBiLSTM()


def load_neural_bundle() -> dict[str, Any]:
    """Load preprocessing and both neural models; errors are surfaced to the UI."""
    import torch
    from torch import nn
    from tab_transformer_pytorch import TabTransformer

    torch.set_num_threads(1)
    with (DL_ROOT / "dl_models_config_and_metrics.json").open(encoding="utf-8") as file:
        config = json.load(file)
    preprocessor = joblib.load(DL_ROOT / "shared_preprocessor.joblib")
    category_counts = [int(count) for count in config["dataset_info"]["category_counts"]]

    transformer_config = config["models"]["TabTransformer"]
    hp = transformer_config["hyperparameters"]
    transformer = TabTransformer(
        categories=tuple(category_counts),
        num_continuous=len(NUM_COLUMNS),
        dim=int(hp["dim"]),
        depth=int(hp["depth"]),
        heads=int(hp["heads"]),
        attn_dropout=float(hp["dropout"]),
        ff_dropout=float(hp["dropout"]),
        mlp_hidden_mults=(2, 1),
        mlp_act=nn.ReLU(),
    )
    transformer_state = torch.load(
        DL_ROOT / transformer_config["weights_file"], map_location="cpu", weights_only=True
    )
    transformer.load_state_dict(transformer_state)
    transformer.eval()

    lstm_config = config["models"]["Tabular_BiLSTM"]
    lstm = _build_lstm(torch, category_counts, config)
    lstm_state = torch.load(
        DL_ROOT / lstm_config["weights_file"], map_location="cpu", weights_only=True
    )
    lstm.load_state_dict(lstm_state)
    lstm.eval()

    categorical_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    categories = [
        [str(value) for value in feature_categories]
        for feature_categories in categorical_encoder.categories_
    ]
    return {
        "torch": torch,
        "preprocessor": preprocessor,
        "categories": categories,
        "models": {
            "TabTransformer": (transformer, float(transformer_config["best_threshold"])),
            "Tabular BiLSTM": (lstm, float(lstm_config["best_threshold"])),
        },
        "metrics": {
            "TabTransformer": transformer_config["metrics"],
            "Tabular BiLSTM": lstm_config["metrics"],
        },
    }


def prepare_neural_csv_features(bundle: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw or ordinal-encoded CSV values into the preprocessor's raw schema."""
    source_columns = {"_".join(str(column).strip().split()).casefold(): column for column in frame.columns}
    required = CAT_COLUMNS + NUM_COLUMNS
    missing = [column for column in required if "_".join(column.split()).casefold() not in source_columns]
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))

    prepared = frame.loc[:, [source_columns["_".join(column.split()).casefold()] for column in required]].copy()
    prepared.columns = required
    for column, choices in zip(CAT_COLUMNS, bundle["categories"]):
        allowed = {str(value).strip().casefold(): str(value) for value in choices}
        converted = []
        for value in prepared[column]:
            if pd.isna(value) or str(value).strip() == "":
                converted.append(np.nan)
                continue
            label = str(value).strip()
            matched = allowed.get(label.casefold())
            if matched is not None:
                converted.append(matched)
                continue
            numeric_code = pd.to_numeric(pd.Series([label]), errors="coerce").iloc[0]
            if pd.notna(numeric_code) and float(numeric_code).is_integer():
                code = int(numeric_code)
                if 0 <= code < len(choices):
                    converted.append(choices[code])
                    continue
            raise ValueError(f"Unknown category in '{column}': {label}")
        prepared[column] = converted

    for column in NUM_COLUMNS:
        prepared[column] = pd.to_numeric(prepared[column].replace(r"^\s*$", np.nan, regex=True), errors="coerce")
    zero_tenure = pd.to_numeric(prepared["Tenure Months"], errors="coerce").eq(0)
    prepared["Total Charges"] = prepared["Total Charges"].mask(prepared["Total Charges"].isna() & zero_tenure, 0.0)
    return prepared


def predict_churn_batch(bundle: dict[str, Any], model_name: str, frame: pd.DataFrame) -> pd.DataFrame:
    """Score a batch and return both class labels and churn/not-churn probabilities."""
    torch = bundle["torch"]
    model, threshold = bundle["models"][model_name]
    raw = prepare_neural_csv_features(bundle, frame)
    transformed = np.asarray(bundle["preprocessor"].transform(raw), dtype=np.float32)
    categorical = torch.as_tensor(transformed[:, : len(CAT_COLUMNS)], dtype=torch.long)
    continuous = torch.as_tensor(transformed[:, len(CAT_COLUMNS) :], dtype=torch.float32)
    with torch.inference_mode():
        logits = model(categorical, continuous)
        churn_probability = torch.sigmoid(logits.reshape(-1)).cpu().numpy()
    predictions = (churn_probability >= threshold).astype("int64")
    return pd.DataFrame({
        "Prediction": predictions,
        "Decision": np.where(predictions == 1, "Churn", "Not churn"),
        "Churn probability": churn_probability,
        "Not churn probability": 1.0 - churn_probability,
        "Decision threshold": threshold,
    }, index=frame.index)


def predict_churn(bundle: dict[str, Any], model_name: str, record: dict[str, Any]) -> tuple[float, int, float]:
    """Return churn probability, thresholded class (1=churn), and threshold."""
    scored = predict_churn_batch(bundle, model_name, pd.DataFrame([record]))
    row = scored.iloc[0]
    return float(row["Churn probability"]), int(row["Prediction"]), float(row["Decision threshold"])
