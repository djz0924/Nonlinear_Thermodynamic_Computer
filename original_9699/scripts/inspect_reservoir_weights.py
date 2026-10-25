#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path
import numpy as np

MAGIC = b"THERMO_WGT_V1\x00\x00\x00"


def read_u64(f) -> int:
    data = f.read(8)
    if len(data) != 8:
        raise ValueError("Unexpected EOF")
    return struct.unpack("<Q", data)[0]


def read_i64(f) -> int:
    data = f.read(8)
    if len(data) != 8:
        raise ValueError("Unexpected EOF")
    return struct.unpack("<q", data)[0]


def read_vector(f) -> np.ndarray:
    n = read_u64(f)
    data = f.read(n * 8)
    if len(data) != n * 8:
        raise ValueError("Unexpected EOF in vector")
    return np.frombuffer(data, dtype="<f8").copy()


def load_weights(path: Path) -> dict:
    with path.open("rb") as f:
        magic = f.read(16)
        if magic != MAGIC:
            raise ValueError(f"Bad weight magic in {path}: {magic!r}")
        N, D, C = read_i64(f), read_i64(f), read_i64(f)
        W = read_vector(f)
        K = read_vector(f)
        b = read_vector(f)
        Fout = read_vector(f)
        gout = read_vector(f)
    if W.size != N * N or K.size != N * D or b.size != N:
        raise ValueError(f"Inconsistent dimensions in {path}")
    return {
        "N": int(N), "D": int(D), "C": int(C),
        "W": W.reshape(N, N),
        "K": K.reshape(N, D),
        "b": b,
        "Fout": Fout.reshape(C, N),
        "gout": gout,
    }


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(name: str, path: Path) -> dict:
    w = load_weights(path)
    W = w["W"]
    norm = np.linalg.norm(W, ord="fro")
    symmetry_error = float(np.linalg.norm(W - W.T, ord="fro") / max(norm, 1e-30))
    eig = np.linalg.eigvals(W)
    result = {
        "name": name,
        "path": str(path),
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "num_neurons": w["N"],
        "input_dim": w["D"],
        "output_dim": w["C"],
        "W": {
            "frobenius_norm": float(norm),
            "spectral_radius": float(np.max(np.abs(eig))),
            "max_real_eigenvalue": float(np.max(np.real(eig))),
            "symmetry_error": symmetry_error,
            "diagonal_max_abs": float(np.max(np.abs(np.diag(W)))),
            "mean": float(W.mean()),
            "std": float(W.std()),
            "min": float(W.min()),
            "max": float(W.max())
        },
        "K": {
            "frobenius_norm": float(np.linalg.norm(w["K"], ord="fro")),
            "mean": float(w["K"].mean()),
            "std": float(w["K"].std()),
            "min": float(w["K"].min()),
            "max": float(w["K"].max())
        },
        "b": {
            "l2_norm": float(np.linalg.norm(w["b"])),
            "mean": float(w["b"].mean()),
            "std": float(w["b"].std())
        }
    }
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", nargs=2, action="append", metavar=("NAME", "WEIGHTS"), required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = {"schema_version": 2, "models": []}
    for name, raw_path in args.model:
        report["models"].append(summarize(name, Path(raw_path)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
