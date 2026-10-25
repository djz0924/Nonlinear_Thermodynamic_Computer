#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from readout_io import load_features


def standardize(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, ddof=1, keepdims=True)
    std[std < 1e-12] = 1.0
    return (X - mean) / std


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    XtY = X.T @ Y
    numerator = np.sum(XtY * XtY)
    xx = np.sum((X.T @ X) ** 2)
    yy = np.sum((Y.T @ Y) ** 2)
    return float(numerator / np.sqrt(max(xx * yy, 1e-300)))


def normalized_cross_covariance(X: np.ndarray, Y: np.ndarray) -> float:
    cross = np.linalg.norm(X.T @ Y, ord="fro")
    xx = np.linalg.norm(X.T @ X, ord="fro")
    yy = np.linalg.norm(Y.T @ Y, ord="fro")
    return float(cross / np.sqrt(max(xx * yy, 1e-300)))


def inv_sqrt_psd(A: np.ndarray, ridge: float) -> np.ndarray:
    values, vectors = np.linalg.eigh(A)
    values = np.maximum(values, ridge)
    return (vectors * (1.0 / np.sqrt(values))) @ vectors.T


def canonical_correlations(X: np.ndarray, Y: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    n = max(1, X.shape[0] - 1)
    Cxx = X.T @ X / n
    Cyy = Y.T @ Y / n
    Cxy = X.T @ Y / n
    T = inv_sqrt_psd(Cxx, ridge) @ Cxy @ inv_sqrt_psd(Cyy, ridge)
    return np.clip(np.linalg.svd(T, compute_uv=False), 0.0, 1.0)


def effective_rank(X: np.ndarray) -> tuple[float, float, float]:
    covariance = X.T @ X / max(1, X.shape[0] - 1)
    eig = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
    positive = eig[eig > 1e-14 * max(float(eig.max(initial=0.0)), 1.0)]
    if positive.size == 0:
        return 0.0, 0.0, float("inf")
    p = positive / positive.sum()
    entropy_rank = float(np.exp(-np.sum(p * np.log(p))))
    stable_rank = float(positive.sum() / positive.max())
    condition = float(positive.max() / positive.min())
    return entropy_rank, stable_rank, condition


def load_predictions(path: Path):
    df = pd.read_csv(path)
    required = {"index", "label", "predicted"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} must contain index,label,predicted")
    return df[["index", "label", "predicted"]].copy()


def error_pair_metrics(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    merged = a.merge(b, on=["index", "label"], suffixes=("_a", "_b"), validate="one_to_one")
    ea = merged["predicted_a"].to_numpy() != merged["label"].to_numpy()
    eb = merged["predicted_b"].to_numpy() != merged["label"].to_numpy()
    intersection = int(np.sum(ea & eb))
    union = int(np.sum(ea | eb))
    disagreement = float(np.mean(merged["predicted_a"].to_numpy() != merged["predicted_b"].to_numpy()))
    double_fault = float(np.mean(ea & eb))
    return {
        "errors_a": int(ea.sum()),
        "errors_b": int(eb.sum()),
        "error_intersection": intersection,
        "error_union": union,
        "wrong_set_jaccard": float(intersection / union) if union else 0.0,
        "prediction_disagreement": disagreement,
        "double_fault": double_fault,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Feature-dependence and error-set complementarity analysis")
    p.add_argument("--model", nargs=3, action="append", required=True, metavar=("NAME", "FEATURES", "PREDICTIONS"))
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--max-samples", type=int, default=5000)
    p.add_argument("--sample-seed", type=int, default=20260609)
    p.add_argument("--cca-top", type=int, default=10)
    args = p.parse_args()

    names, matrices, predictions = [], [], []
    index_ref = label_ref = None
    for name, feature_path, prediction_path in args.model:
        index, label, X, _ = load_features(feature_path)
        if index_ref is None:
            index_ref, label_ref = index, label
        elif not np.array_equal(index_ref, index) or not np.array_equal(label_ref, label):
            raise ValueError(f"Feature index/label mismatch for {name}")
        names.append(name)
        matrices.append(X)
        predictions.append(load_predictions(Path(prediction_path)))

    rng = np.random.default_rng(args.sample_seed)
    if len(index_ref) > args.max_samples:
        selected = np.sort(rng.choice(len(index_ref), size=args.max_samples, replace=False))
    else:
        selected = np.arange(len(index_ref))
    Z = [standardize(X[selected]) for X in matrices]

    model_rows = []
    for name, X in zip(names, Z):
        erank, srank, condition = effective_rank(X)
        model_rows.append({
            "model": name,
            "samples": X.shape[0],
            "feature_dim": X.shape[1],
            "effective_rank_entropy": erank,
            "stable_rank": srank,
            "covariance_condition_number": condition,
        })

    pair_rows = []
    cka_matrix = np.eye(len(names))
    cross_matrix = np.eye(len(names))
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            cka = linear_cka(Z[i], Z[j])
            cross = normalized_cross_covariance(Z[i], Z[j])
            cca = canonical_correlations(Z[i], Z[j])
            errors = error_pair_metrics(predictions[i], predictions[j])
            row = {
                "model_a": names[i],
                "model_b": names[j],
                "linear_cka": cka,
                "normalized_cross_covariance": cross,
                "cca_mean_top_k": float(np.mean(cca[: args.cca_top])),
                "cca_max": float(cca[0]) if len(cca) else 0.0,
            }
            row.update(errors)
            pair_rows.append(row)
            cka_matrix[i, j] = cka_matrix[j, i] = cka
            cross_matrix[i, j] = cross_matrix[j, i] = cross

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(model_rows).to_csv(args.out_dir / "feature_geometry_by_model.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(args.out_dir / "response_diversity_pairs.csv", index=False)
    pd.DataFrame(cka_matrix, index=names, columns=names).to_csv(args.out_dir / "linear_cka_matrix.csv")
    pd.DataFrame(cross_matrix, index=names, columns=names).to_csv(args.out_dir / "cross_covariance_matrix.csv")
    report = {
        "schema_version": 2,
        "computed_on": "training_or_validation_features_only",
        "sample_count": int(len(selected)),
        "sample_seed": args.sample_seed,
        "models": model_rows,
        "pairs": pair_rows,
    }
    (args.out_dir / "response_diversity_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(pair_rows).to_string(index=False))


if __name__ == "__main__":
    main()
