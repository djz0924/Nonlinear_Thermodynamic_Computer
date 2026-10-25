#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
import statistics
from pathlib import Path

from run_locked_protocol import ROOT, Protocol, make_variant, run, sha256, csv_eval_summary


def main() -> None:
    p = argparse.ArgumentParser(description="Run predeclared trajectory/readout seeds with locked hyperparameters")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "paper_v2.json")
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--confirm-test-suite", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    protocol = Protocol(args.config.resolve())
    lock_path = ROOT / "artifacts" / "locked_hyperparameters.json"
    if not lock_path.exists():
        raise SystemExit("Run validation and lock before multiseed evaluation")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    protocol.verify_lock_integrity(lock)
    primary_entry = lock["variants"][lock["primary_variant_key"]]
    definition = primary_entry["definition"]
    hp = primary_entry["readout"]
    stats_cfg = protocol.cfg["statistics"]

    if args.split == "test":
        if not args.confirm_test_suite:
            raise SystemExit("Official multiseed test is gated; pass --confirm-test-suite")
        sentinel = ROOT / "artifacts" / "MULTISEED_TEST_EVALUATED.json"
        other_sentinels = [
            ROOT / "artifacts" / "TEST_EVALUATED.json",
            ROOT / "artifacts" / "TEST_MATRIX_EVALUATED.json",
        ]
        existing = [x for x in [sentinel, *other_sentinels] if x.exists()]
        if existing and not args.force:
            raise SystemExit(f"An official test sentinel already exists: {existing[0]}")
        sentinel.parent.mkdir(parents=True, exist_ok=True)
        sentinel.write_text(json.dumps({
            "status": "started",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "locked_hyperparameters_sha256": sha256(lock_path),
        }, indent=2) + "\n", encoding="utf-8")
        train_split, eval_split = "train60000", "test10000"
    else:
        sentinel = None
        train_split, eval_split = "train55k", "val5k"

    base = protocol.results_root / f"multiseed_{args.split}"
    rows = []
    original_seed = protocol.dynamics["seed"]
    for trajectory_seed in stats_cfg["trajectory_seeds"]:
        protocol.dynamics["seed"] = int(trajectory_seed)
        variant = make_variant(
            f"primary_trajseed_{trajectory_seed}",
            definition["reservoirs"],
            definition["moment_basis"],
            definition["M"],
            definition["seed_policy"],
            definition["conditions"],
        )
        seed_dir = base / f"trajectory_seed_{trajectory_seed}"
        train_features = protocol.extract(variant, train_split, seed_dir / f"features_{train_split}")
        eval_features = protocol.extract(variant, eval_split, seed_dir / f"features_{eval_split}")

        for readout_seed in stats_cfg["readout_seeds"]:
            trial = seed_dir / f"readout_seed_{readout_seed}"
            readout_dir = trial / "train"
            eval_dir = trial / "eval"
            readout_dir.mkdir(parents=True, exist_ok=True)
            readout_path = readout_dir / "readout_weights.csv"
            run([
                protocol.compute["legacy_binary"],
                "--mode", "mnist-train-readout",
                "--out-dir", str(readout_dir),
                "--features-in", str(train_features),
                "--readout-out", str(readout_path),
                "--epochs", str(hp["epochs"]),
                "--batch-size", str(hp["batch_size"]),
                "--lr", str(hp["lr"]),
                "--l2", str(hp["l2"]),
                "--seed", str(readout_seed),
                "--output-dim", str(protocol.dataset["num_classes"]),
            ])
            run([
                protocol.compute["legacy_binary"],
                "--mode", "mnist-eval-feature-file",
                "--out-dir", str(eval_dir),
                "--features-in", str(eval_features),
                "--readout-in", str(readout_path),
                "--output-dim", str(protocol.dataset["num_classes"]),
            ])
            summary = csv_eval_summary(eval_dir / "feature_file_eval_summary.csv")
            rows.append({
                "split": args.split,
                "trajectory_seed": trajectory_seed,
                "readout_seed": readout_seed,
                **summary,
                "predictions": str(eval_dir / "feature_file_predictions.csv"),
            })
    protocol.dynamics["seed"] = original_seed

    base.mkdir(parents=True, exist_ok=True)
    with (base / "multiseed_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    accuracies = [row["accuracy"] for row in rows]
    report = {
        "schema_version": 2,
        "split": args.split,
        "predeclared_trajectory_seeds": stats_cfg["trajectory_seeds"],
        "predeclared_readout_seeds": stats_cfg["readout_seeds"],
        "runs": len(rows),
        "mean_accuracy": statistics.fmean(accuracies),
        "std_accuracy": statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0,
        "min_accuracy": min(accuracies),
        "max_accuracy": max(accuracies),
        "summary_csv": str(base / "multiseed_summary.csv"),
    }
    (base / "multiseed_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))

    if sentinel is not None:
        sentinel_data = {
            "status": "completed",
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "locked_hyperparameters_sha256": sha256(lock_path),
            "report": report,
            "summary_sha256": sha256(base / "multiseed_summary.csv"),
        }
        sentinel.write_text(json.dumps(sentinel_data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
