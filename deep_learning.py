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


def predict_churn(bundle: dict[str, Any], model_name: str, record: dict[str, Any]) -> tuple[float, int, float]:
    """Return churn probability, thresholded class (1=churn), and threshold."""
    torch = bundle["torch"]
    model, threshold = bundle["models"][model_name]
    raw = pd.DataFrame([record], columns=CAT_COLUMNS + NUM_COLUMNS)
    transformed = np.asarray(bundle["preprocessor"].transform(raw), dtype=np.float32)
    categorical = torch.as_tensor(transformed[:, : len(CAT_COLUMNS)], dtype=torch.long)
    continuous = torch.as_tensor(transformed[:, len(CAT_COLUMNS) :], dtype=torch.float32)
    with torch.inference_mode():
        logits = model(categorical, continuous)
        probability = float(torch.sigmoid(logits.reshape(-1)[0]).item())
    return probability, int(probability >= threshold), threshold
