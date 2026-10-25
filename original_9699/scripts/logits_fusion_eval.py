#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp

from readout_io import load_model_logits


def metrics(logits: np.ndarray, y: np.ndarray) -> dict:
    pred = np.argmax(logits, axis=1)
    correct = pred == y
    return {
        "count": int(len(y)),
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean()),
        "nll": float(np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(y)), y])),
        "predicted": pred,
        "correct_vector": correct,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate frozen validation-fitted fusion parameters")
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument("--model", nargs=3, action="append", required=True, metavar=("NAME", "FEATURES", "READOUT"))
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()

    fit = json.loads(args.fit.read_text(encoding="utf-8"))
    expected = fit["models"]
    supplied = [m[0] for m in args.model]
    if supplied != expected:
        raise ValueError(f"Model order must be {expected}, received {supplied}")

    Ls = []
    index_ref = label_ref = None
    for name, features, readout in args.model:
        index, label, logits = load_model_logits(features, readout)
        if index_ref is None:
            index_ref, label_ref = index, label
        elif not np.array_equal(index_ref, index) or not np.array_equal(label_ref, label):
            raise ValueError(f"Index/label mismatch for {name}")
        Ls.append(logits)
    L = np.stack(Ls, axis=0)
    y = label_ref

    temperatures = np.array([fit["temperatures"][name] for name in expected], dtype=np.float64)
    weights = np.array([fit["convex_weights"][name] for name in expected], dtype=np.float64)
    L_cal = L / temperatures[:, None, None]

    equal_logits = np.mean(L, axis=0)
    weighted_logits = np.tensordot(weights, L_cal, axes=(0, 0))
    Z = np.concatenate([L_cal[r] for r in range(L_cal.shape[0])], axis=1)
    W = np.asarray(fit["stacking"]["W"], dtype=np.float64)
    b = np.asarray(fit["stacking"]["b"], dtype=np.float64)
    stacking_logits = Z @ W.T + b

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, logits in [
        ("equal_logits", equal_logits),
        ("validation_weighted_temperature_scaled_logits", weighted_logits),
        ("logit_stacking_30d", stacking_logits),
    ]:
        result = metrics(logits, y)
        summary.append({k: v for k, v in result.items() if k not in {"predicted", "correct_vector"}} | {"method": name})
        pd.DataFrame({
            "index": index_ref,
            "label": y,
            "predicted": result["predicted"],
            "correct": result["correct_vector"].astype(np.int8),
        }).to_csv(args.out_dir / f"{name}_predictions.csv", index=False)

    pd.DataFrame(summary)[["method", "count", "correct", "accuracy", "nll"]].to_csv(
        args.out_dir / "fusion_eval_summary.csv", index=False
    )
    print(pd.DataFrame(summary)[["method", "count", "correct", "accuracy", "nll"]].to_string(index=False))


if __name__ == "__main__":
    main()
