#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import struct
from pathlib import Path
import numpy as np


def read_idx_labels(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        magic, count = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX label magic in {path}: {magic}")
        data = np.frombuffer(f.read(), dtype=np.uint8)
    if len(data) != count:
        raise ValueError(f"Expected {count} labels, found {len(data)}")
    return data


def write_split(path: Path, indices: np.ndarray, labels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "label"])
        for idx in indices:
            writer.writerow([int(idx), int(labels[idx])])


def main() -> None:
    p = argparse.ArgumentParser(description="Create a deterministic stratified 55k/5k development split")
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--train-out", type=Path, required=True)
    p.add_argument("--val-out", type=Path, required=True)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260609)
    args = p.parse_args()

    labels = read_idx_labels(args.labels)
    rng = np.random.default_rng(args.seed)
    classes, counts = np.unique(labels, return_counts=True)
    raw = counts / counts.sum() * args.val_size
    per_class = np.floor(raw).astype(int)
    remainder = args.val_size - int(per_class.sum())
    order = np.argsort(-(raw - per_class))
    per_class[order[:remainder]] += 1

    val_parts = []
    train_parts = []
    for cls, n_val in zip(classes, per_class):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])

    val_idx = np.concatenate(val_parts)
    train_idx = np.concatenate(train_parts)
    rng.shuffle(val_idx)
    rng.shuffle(train_idx)

    if len(val_idx) != args.val_size:
        raise RuntimeError("Validation split size mismatch")
    if np.intersect1d(train_idx, val_idx).size:
        raise RuntimeError("Train and validation splits overlap")
    if len(train_idx) + len(val_idx) != len(labels):
        raise RuntimeError("Split does not cover the full training set")

    write_split(args.train_out, train_idx, labels)
    write_split(args.val_out, val_idx, labels)
    print(f"Wrote {len(train_idx)} train indices to {args.train_out}")
    print(f"Wrote {len(val_idx)} validation indices to {args.val_out}")


if __name__ == "__main__":
    main()
