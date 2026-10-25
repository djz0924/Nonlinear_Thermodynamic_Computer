#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp

from readout_io import load_model_logits


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nll(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    result = minimize_scalar(
        lambda log_t: nll(logits / np.exp(log_t), y),
        bounds=(-4.0, 4.0),
        method="bounded",
        options={"xatol": 1e-8},
    )
    if not result.success:
        raise RuntimeError(f"Temperature optimization failed: {result.message}")
    return float(np.exp(result.x))


def softmax_weights(theta: np.ndarray) -> np.ndarray:
    z = theta - np.max(theta)
    e = np.exp(z)
    return e / e.sum()


def fit_convex_weights(logits: np.ndarray, y: np.ndarray) -> np.ndarray:
    # logits shape [R,S,C]
    result = minimize(
        lambda theta: nll(np.tensordot(softmax_weights(theta), logits, axes=(0, 0)), y),
        np.zeros(logits.shape[0]),
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 1000},
    )
    if not result.success and not np.isfinite(result.fun):
        raise RuntimeError(f"Weight optimization failed: {result.message}")
    return softmax_weights(result.x)


def fit_stacking(Z: np.ndarray, y: np.ndarray, classes: int, l2: float) -> tuple[np.ndarray, np.ndarray]:
    samples, dim = Z.shape

    def objective(flat: np.ndarray):
        W = flat[: classes * dim].reshape(classes, dim)
        b = flat[classes * dim :]
        scores = Z @ W.T + b
        prob = np.exp(scores - logsumexp(scores, axis=1, keepdims=True))
        loss = -np.mean(np.log(np.maximum(prob[np.arange(samples), y], 1e-300)))
        loss += 0.5 * l2 * np.sum(W * W)
        prob[np.arange(samples), y] -= 1.0
        grad_W = prob.T @ Z / samples + l2 * W
        grad_b = prob.mean(axis=0)
        return float(loss), np.concatenate([grad_W.ravel(), grad_b])

    x0 = np.zeros(classes * dim + classes, dtype=np.float64)
    result = minimize(
        lambda x: objective(x)[0],
        x0,
        jac=lambda x: objective(x)[1],
        method="L-BFGS-B",
        options={"maxiter": 1000, "ftol": 1e-12, "gtol": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"Stacking optimization failed: {result.message}")
    return result.x[: classes * dim].reshape(classes, dim), result.x[classes * dim :]


def accuracy(logits: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(logits, axis=1) == y))


def main() -> None:
    p = argparse.ArgumentParser(description="Fit all late-fusion parameters on validation data only")
    p.add_argument("--model", nargs=3, action="append", required=True, metavar=("NAME", "FEATURES", "READOUT"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stacking-l2", type=float, default=1e-3)
    args = p.parse_args()

    names = []
    logits_list = []
    sources = []
    index_ref = label_ref = None
    for name, features, readout in args.model:
        index, label, logits = load_model_logits(features, readout)
        if index_ref is None:
            index_ref, label_ref = index, label
        elif not np.array_equal(index_ref, index) or not np.array_equal(label_ref, label):
            raise ValueError(f"Validation index/label mismatch for {name}")
        names.append(name)
        logits_list.append(logits)
        sources.append({
            "name": name,
            "features": str(Path(features)),
            "features_sha256": sha256(features),
            "readout": str(Path(readout)),
            "readout_sha256": sha256(readout),
        })

    L = np.stack(logits_list, axis=0)
    y = label_ref
    classes = L.shape[2]
    temperatures = np.array([fit_temperature(L[r], y) for r in range(L.shape[0])])
    L_cal = L / temperatures[:, None, None]
    weights = fit_convex_weights(L_cal, y)
    equal = np.mean(L, axis=0)
    weighted = np.tensordot(weights, L_cal, axes=(0, 0))

    Z = np.concatenate([L_cal[r] for r in range(L_cal.shape[0])], axis=1)
    stack_W, stack_b = fit_stacking(Z, y, classes, args.stacking_l2)
    stack_logits = Z @ stack_W.T + stack_b

    result = {
        "schema_version": 2,
        "fitted_on": "validation_only",
        "models": names,
        "validation_samples": int(len(y)),
        "sources": sources,
        "temperatures": {name: float(t) for name, t in zip(names, temperatures)},
        "convex_weights": {name: float(w) for name, w in zip(names, weights)},
        "stacking": {
            "input_dim": int(Z.shape[1]),
            "output_dim": int(classes),
            "l2": args.stacking_l2,
            "W": stack_W.tolist(),
            "b": stack_b.tolist(),
        },
        "validation_metrics": {
            "equal_logits_accuracy": accuracy(equal, y),
            "temperature_weighted_accuracy": accuracy(weighted, y),
            "stacking_accuracy": accuracy(stack_logits, y),
            "equal_logits_nll": nll(equal, y),
            "temperature_weighted_nll": nll(weighted, y),
            "stacking_nll": nll(stack_logits, y),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
