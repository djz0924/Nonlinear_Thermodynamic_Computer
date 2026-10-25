#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def common_args(cfg: dict, train_images: str, train_labels: str) -> list[str]:
    dataset = cfg["dataset"]
    d = cfg["dynamics"]
    return [
        "--mnist-images", train_images,
        "--mnist-labels", train_labels,
        "--max-images", "55000",
        "--num-neurons", str(d["N"]),
        "--input-dim", str(dataset["input_dim"]),
        "--output-dim", str(dataset["num_classes"]),
        "--J2", str(d["J2"]),
        "--J4", str(d["J4"]),
        "--mu", str(d["mu"]),
        "--kBT", str(d["kBT"]),
        "--dt", str(d["dt"]),
        "--tf", str(d["tf"]),
        "--boundary", d["boundary"],
        "--clip-x", str(d["clip_x"]),
        "--threads", str(cfg["compute"]["omp_threads"]),
    ]


def training_args(stage: dict) -> list[str]:
    args = [
        "--epochs", str(stage["epochs"]),
        "--batch-size", str(stage["batch_size"]),
        "--k-lr", str(stage["k_lr"]),
        "--f-lr", str(stage["f_lr"]),
        "--l2-k", str(stage["l2_k"]),
        "--l2-f", str(stage["l2_f"]),
    ]
    if not stage.get("train_bias", True):
        args.append("--no-train-bias")
    if stage.get("zero_recurrent_w", False):
        args.append("--zero-recurrent-w")
    return args


def main() -> None:
    p = argparse.ArgumentParser(description="Build K1/K2/K3 exactly from a paper-v2 config")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "paper_v2_mnist.json")
    p.add_argument("--binary", default=None)
    p.add_argument("--python", default=sys.executable)
    args = p.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    dataset = cfg["dataset"]
    binary = args.binary or cfg["compute"]["legacy_binary"]
    if not (ROOT / binary).exists() and not Path(binary).exists():
        raise SystemExit(f"Missing legacy binary: {binary}")
    os.environ["OMP_NUM_THREADS"] = str(cfg["compute"]["omp_threads"])

    # Create immutable split and the subset IDX files used by the surrogate trainer.
    train_indices = ROOT / dataset["train_indices"]
    val_indices = ROOT / dataset["validation_indices"]
    if not train_indices.exists() or not val_indices.exists():
        run([
            args.python, "scripts/make_mnist_splits.py",
            "--labels", dataset["train_labels"],
            "--train-out", dataset["train_indices"],
            "--val-out", dataset["validation_indices"],
            "--val-size", "5000",
            "--seed", str(cfg["dynamics"]["seed"]),
        ])

    subset_pairs = [
        (dataset["train_indices"], dataset["train_subset_images"], dataset["train_subset_labels"]),
        (dataset["validation_indices"], dataset["validation_subset_images"], dataset["validation_subset_labels"]),
    ]
    for indices, images_out, labels_out in subset_pairs:
        if not (ROOT / images_out).exists() or not (ROOT / labels_out).exists():
            run([
                args.python, "scripts/make_idx_subset.py",
                "--images", dataset["train_images"],
                "--labels", dataset["train_labels"],
                "--indices", indices,
                "--images-out", images_out,
                "--labels-out", labels_out,
            ])

    common = common_args(cfg, dataset["train_subset_images"], dataset["train_subset_labels"])
    reservoirs = {r["name"]: r for r in cfg["reservoirs"]}
    for reservoir in reservoirs.values():
        (ROOT / reservoir["weights"]).parent.mkdir(parents=True, exist_ok=True)
    training_root = ROOT / "artifacts" / "training" / cfg["experiment_name"]
    training_root.mkdir(parents=True, exist_ok=True)

    # K1: independent energy-polynomial surrogate.
    k1 = reservoirs["K1"]
    if k1.get("initialization") != "independent_random":
        raise ValueError("K1 must be configured as independent_random")
    k1_dir = training_root / "K1"
    run([
        binary,
        "--mode", k1["training"]["mode"],
        "--out-dir", str(k1_dir),
        *common,
        "--seed", str(k1["seed"]),
        "--sW", str(k1["sW"]),
        "--sK", str(k1["sK"]),
        "--sB", str(k1["sB"]),
        "--sF", str(k1["sF"]),
        "--weights-out", k1["weights"],
        "--readout-out", str(k1_dir / "surrogate_readout.csv"),
        *training_args(k1["training"]),
    ])

    # K2: independent mean-response surrogate followed by energy refinement.
    k2 = reservoirs["K2"]
    k2_mean_dir = training_root / "K2_mean"
    k2_energy_dir = training_root / "K2_energy"
    k2_mean_weights = k2_mean_dir / "K2_mean.bin"
    run([
        binary,
        "--mode", k2["mean_training"]["mode"],
        "--out-dir", str(k2_mean_dir),
        *common,
        "--seed", str(k2["seed"]),
        "--sW", str(k2["sW"]),
        "--sK", str(k2["sK"]),
        "--sB", str(k2["sB"]),
        "--sF", str(k2["sF"]),
        "--weights-out", str(k2_mean_weights),
        "--readout-out", str(k2_mean_dir / "surrogate_readout.csv"),
        *training_args(k2["mean_training"]),
    ])
    run([
        binary,
        "--mode", k2["energy_refinement"]["mode"],
        "--out-dir", str(k2_energy_dir),
        *common,
        "--seed", str(k2["seed"]),
        "--sW", str(k2["sW"]),
        "--sK", str(k2["sK"]),
        "--sB", str(k2["sB"]),
        "--sF", str(k2["sF"]),
        "--weights-in", str(k2_mean_weights),
        "--weights-out", k2["weights"],
        "--readout-out", str(k2_energy_dir / "surrogate_readout.csv"),
        *training_args(k2["energy_refinement"]),
    ])

    # K3: independent initialization.  No --weights-in is permitted here.
    k3 = reservoirs["K3"]
    if k3.get("initialization") != "independent_random":
        raise ValueError("K3 must be configured as independent_random")
    k3_dir = training_root / "K3"
    run([
        binary,
        "--mode", k3["training"]["mode"],
        "--out-dir", str(k3_dir),
        *common,
        "--seed", str(k3["seed"]),
        "--sW", str(k3["sW"]),
        "--sK", str(k3["sK"]),
        "--sB", str(k3["sB"]),
        "--sF", str(k3["sF"]),
        "--weights-out", k3["weights"],
        "--readout-out", str(k3_dir / "surrogate_readout.csv"),
        *training_args(k3["training"]),
    ])

    metadata_name = "weights_metadata.json" if dataset["name"] == "MNIST" else f"{dataset['name'].lower().replace('-', '_')}_weights_metadata.json"
    metadata_path = ROOT / "artifacts" / metadata_name
    run([
        args.python, "scripts/inspect_reservoir_weights.py",
        "--model", "K1", k1["weights"],
        "--model", "K2", k2["weights"],
        "--model", "K3", k3["weights"],
        "--out", str(metadata_path.relative_to(ROOT)),
    ])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["experiment_name"] = cfg["experiment_name"]
    metadata["dataset"] = dataset["name"]
    metadata["dynamics"] = cfg["dynamics"]
    metadata["provenance"] = {name: reservoirs[name] for name in ("K1", "K2", "K3")}
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Reservoir construction completed with config-locked provenance.")


if __name__ == "__main__":
    main()
