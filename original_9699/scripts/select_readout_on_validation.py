#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import json
import shutil
import statistics
import subprocess
from pathlib import Path


def parse_grid(text: str, cast):
    values = [cast(x.strip()) for x in text.split(",") if x.strip()]
    if not values:
        raise ValueError("Empty grid")
    return values


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def read_eval_summary(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise RuntimeError(f"Expected one row in {path}")
    row = rows[0]
    return {
        "count": int(row["count"]),
        "correct": int(row["correct"]),
        "accuracy": float(row["accuracy"]),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Select readout hyperparameters using validation data only. "
            "Hyperparameters are ranked by mean validation accuracy across "
            "predeclared readout seeds; the seed itself is never selected."
        )
    )
    p.add_argument("--binary", default="./build_cuda/thermo_cpp")
    p.add_argument("--train-features", type=Path, required=True)
    p.add_argument("--val-features", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--output-dim", type=int, default=10)
    p.add_argument("--l2-grid", default="1e-5,3e-5,1e-4,3e-4,1e-3,3e-3,1e-2")
    p.add_argument("--lr-grid", default="0.01,0.03,0.05")
    p.add_argument("--epochs-grid", default="100,200,400")
    p.add_argument("--seeds", default="20260621,20260622,20260623,20260624,20260625")
    p.add_argument("--batch-size", type=int, default=128)
    args = p.parse_args()

    l2_values = parse_grid(args.l2_grid, float)
    lr_values = parse_grid(args.lr_grid, float)
    epoch_values = parse_grid(args.epochs_grid, int)
    seeds = parse_grid(args.seeds, int)
    canonical_seed = seeds[0]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    trial_rows: list[dict] = []
    aggregate_rows: list[dict] = []
    canonical_readouts: dict[tuple[float, float, int], Path] = {}

    for l2, lr, epochs in itertools.product(l2_values, lr_values, epoch_values):
        seed_accuracies: list[float] = []
        seed_correct: list[int] = []
        for seed in seeds:
            tag = f"l2_{l2:.12g}_lr_{lr:.12g}_ep_{epochs}_seed_{seed}".replace("+", "")
            trial = args.out_dir / "trials" / tag
            train_out = trial / "train"
            eval_out = trial / "val"
            readout = train_out / "readout_weights.csv"
            train_out.mkdir(parents=True, exist_ok=True)

            run([
                args.binary,
                "--mode", "mnist-train-readout",
                "--out-dir", str(train_out),
                "--features-in", str(args.train_features),
                "--readout-out", str(readout),
                "--epochs", str(epochs),
                "--batch-size", str(args.batch_size),
                "--lr", str(lr),
                "--l2", str(l2),
                "--seed", str(seed),
                "--output-dim", str(args.output_dim),
            ])
            run([
                args.binary,
                "--mode", "mnist-eval-feature-file",
                "--out-dir", str(eval_out),
                "--features-in", str(args.val_features),
                "--readout-in", str(readout),
                "--output-dim", str(args.output_dim),
            ])
            summary = read_eval_summary(eval_out / "feature_file_eval_summary.csv")
            trial_row = {
                "l2": l2,
                "lr": lr,
                "epochs": epochs,
                "seed": seed,
                "batch_size": args.batch_size,
                "validation_count": summary["count"],
                "validation_correct": summary["correct"],
                "validation_accuracy": summary["accuracy"],
                "readout": str(readout),
            }
            trial_rows.append(trial_row)
            seed_accuracies.append(summary["accuracy"])
            seed_correct.append(summary["correct"])
            if seed == canonical_seed:
                canonical_readouts[(l2, lr, epochs)] = readout

        aggregate_rows.append({
            "l2": l2,
            "lr": lr,
            "epochs": epochs,
            "batch_size": args.batch_size,
            "seed_count": len(seeds),
            "mean_validation_accuracy": statistics.fmean(seed_accuracies),
            "std_validation_accuracy": statistics.stdev(seed_accuracies) if len(seed_accuracies) > 1 else 0.0,
            "min_validation_accuracy": min(seed_accuracies),
            "max_validation_accuracy": max(seed_accuracies),
            "mean_validation_correct": statistics.fmean(seed_correct),
        })

    # Deterministic tie-breaking: highest mean accuracy, then lowest standard
    # deviation, then fewer epochs, then lower L2, then lower learning rate.
    selected_hp = sorted(
        aggregate_rows,
        key=lambda r: (
            -r["mean_validation_accuracy"],
            r["std_validation_accuracy"],
            r["epochs"],
            r["l2"],
            r["lr"],
        ),
    )[0]
    key = (selected_hp["l2"], selected_hp["lr"], selected_hp["epochs"])
    canonical_readout = canonical_readouts[key]
    best = {
        "l2": selected_hp["l2"],
        "lr": selected_hp["lr"],
        "epochs": selected_hp["epochs"],
        "batch_size": args.batch_size,
        "seed": canonical_seed,
        "seed_policy": "canonical_first_predeclared_seed_not_selected",
        "selection_seed_count": len(seeds),
        "selection_seeds": seeds,
        "selection_mean_validation_accuracy": selected_hp["mean_validation_accuracy"],
        "selection_std_validation_accuracy": selected_hp["std_validation_accuracy"],
        "selection_min_validation_accuracy": selected_hp["min_validation_accuracy"],
        "selection_max_validation_accuracy": selected_hp["max_validation_accuracy"],
        "readout": str(canonical_readout),
    }

    with (args.out_dir / "validation_trial_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(trial_rows[0].keys()))
        writer.writeheader()
        writer.writerows(trial_rows)
    with (args.out_dir / "validation_hyperparameter_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(aggregate_rows[0].keys()))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    (args.out_dir / "best_readout.json").write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(canonical_readout, args.out_dir / "selected_readout.csv")
    scaler = canonical_readout.parent / "feature_scaler.csv"
    if scaler.exists():
        shutil.copy2(scaler, args.out_dir / "selected_feature_scaler.csv")
    print("Selected validation-only hyperparameters by mean across seeds:")
    print(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
