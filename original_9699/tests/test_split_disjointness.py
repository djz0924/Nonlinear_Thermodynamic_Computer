#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, default=Path("splits/mnist_train55k.csv"))
    p.add_argument("--validation", type=Path, default=Path("splits/mnist_val5k.csv"))
    p.add_argument("--expected-total", type=int, default=60000)
    args = p.parse_args()

    train = pd.read_csv(args.train)
    val = pd.read_csv(args.validation)
    for path, frame in [(args.train, train), (args.validation, val)]:
        if "index" not in frame.columns:
            raise SystemExit(f"{path} has no index column")
        if frame["index"].duplicated().any():
            raise SystemExit(f"{path} contains duplicate indices")
    train_set = set(train["index"].astype(int))
    val_set = set(val["index"].astype(int))
    overlap = train_set & val_set
    if overlap:
        raise SystemExit(f"Train/validation overlap: {sorted(overlap)[:20]}")
    if len(train_set) + len(val_set) != args.expected_total:
        raise SystemExit("Split does not cover the expected total")
    if train_set | val_set != set(range(args.expected_total)):
        raise SystemExit("Split indices are not exactly 0..expected_total-1")
    print(f"OK: train={len(train_set)}, validation={len(val_set)}, overlap=0")


if __name__ == "__main__":
    main()
