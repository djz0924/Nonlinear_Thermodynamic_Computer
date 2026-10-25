#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def load_features(path: str | Path):
    path = Path(path)
    df = pd.read_csv(path)
    required = {"index", "label"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} must contain index,label columns")
    feature_cols = [c for c in df.columns if c not in ("index", "label")]
    return (
        df["index"].to_numpy(np.int64),
        df["label"].to_numpy(np.int64),
        df[feature_cols].to_numpy(np.float64),
        feature_cols,
    )


def load_readout(path: str | Path):
    path = Path(path)
    df = pd.read_csv(path, dtype={"section": str, "i": str, "j": str})
    required = {"section", "i", "j", "value"}
    if not required.issubset(df.columns):
        raise ValueError(f"Unsupported readout format in {path}")

    meta = df[df["section"] == "meta"]
    meta_map = {str(r.i): float(r.value) for r in meta.itertuples(index=False)}
    output_dim = int(round(meta_map["output_dim"]))
    feature_dim = int(round(meta_map["feature_dim"]))
    standardized = bool(round(meta_map.get("standardized", 1.0)))

    mean = np.zeros(feature_dim, dtype=np.float64)
    std = np.ones(feature_dim, dtype=np.float64)
    W = np.zeros((output_dim, feature_dim), dtype=np.float64)
    b = np.zeros(output_dim, dtype=np.float64)

    for row in df.itertuples(index=False):
        section = str(row.section)
        if section == "feature_mean":
            mean[int(float(row.i))] = float(row.value)
        elif section == "feature_std":
            std[int(float(row.i))] = float(row.value)
        elif section == "Fout":
            W[int(float(row.i)), int(float(row.j))] = float(row.value)
        elif section == "gout":
            b[int(float(row.i))] = float(row.value)

    std[np.abs(std) < 1e-12] = 1.0
    return {
        "output_dim": output_dim,
        "feature_dim": feature_dim,
        "standardized": standardized,
        "mean": mean,
        "std": std,
        "W": W,
        "b": b,
    }


def compute_logits(X: np.ndarray, model: dict) -> np.ndarray:
    if X.shape[1] != model["feature_dim"]:
        raise ValueError("Feature dimension does not match readout")
    X_use = (X - model["mean"]) / model["std"] if model["standardized"] else X
    return X_use @ model["W"].T + model["b"]


def load_model_logits(feature_path: str | Path, readout_path: str | Path):
    index, label, X, _ = load_features(feature_path)
    model = load_readout(readout_path)
    return index, label, compute_logits(X, model)
