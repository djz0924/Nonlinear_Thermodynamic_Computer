#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"index", "label", "predicted"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} must contain index,label,predicted")
    return df[["index", "label", "predicted"]]


def main() -> None:
    p = argparse.ArgumentParser(description="Exact McNemar and paired-bootstrap comparison")
    p.add_argument("--a", type=Path, required=True)
    p.add_argument("--b", type=Path, required=True)
    p.add_argument("--name-a", default="A")
    p.add_argument("--name-b", default="B")
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--confidence", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=20260609)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    a = load(args.a)
    b = load(args.b)
    merged = a.merge(b, on=["index", "label"], suffixes=("_a", "_b"), validate="one_to_one")
    y = merged["label"].to_numpy()
    ca = merged["predicted_a"].to_numpy() == y
    cb = merged["predicted_b"].to_numpy() == y
    a_only = int(np.sum(ca & ~cb))
    b_only = int(np.sum(~ca & cb))
    discordant = a_only + b_only
    pvalue = 1.0 if discordant == 0 else float(binomtest(min(a_only, b_only), discordant, 0.5, alternative="two-sided").pvalue)

    delta = cb.astype(np.float64) - ca.astype(np.float64)
    rng = np.random.default_rng(args.seed)
    boot = np.empty(args.bootstrap, dtype=np.float64)
    n = len(delta)
    for i in range(args.bootstrap):
        boot[i] = delta[rng.integers(0, n, size=n)].mean()
    alpha = 1.0 - args.confidence
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])

    result = {
        "schema_version": 2,
        "model_a": args.name_a,
        "model_b": args.name_b,
        "count": int(n),
        "accuracy_a": float(ca.mean()),
        "accuracy_b": float(cb.mean()),
        "paired_accuracy_difference_b_minus_a": float(delta.mean()),
        "a_correct_b_wrong": a_only,
        "a_wrong_b_correct": b_only,
        "discordant": discordant,
        "mcnemar_exact_two_sided_p": pvalue,
        "bootstrap_replicates": args.bootstrap,
        "confidence_level": args.confidence,
        "paired_bootstrap_ci": [float(lo), float(hi)],
        "seed": args.seed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
