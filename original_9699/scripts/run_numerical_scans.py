#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from run_locked_protocol import ROOT, Protocol, make_variant, run, csv_eval_summary


def main() -> None:
    p = argparse.ArgumentParser(description="Validation-only dt and clipping sensitivity scans")
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "paper_v2.json")
    p.add_argument("--scan", choices=["dt", "clip"], required=True)
    args = p.parse_args()

    protocol = Protocol(args.config.resolve())
    lock_path = ROOT / "artifacts" / "locked_hyperparameters.json"
    if not lock_path.exists():
        raise SystemExit("Run validation and lock first")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    protocol.verify_lock_integrity(lock)
    entry = lock["variants"][lock["primary_variant_key"]]
    definition = entry["definition"]
    hp = entry["readout"]

    if args.scan == "dt":
        coordinates = [("dt", float(value), protocol.dynamics["boundary"], protocol.dynamics["clip_x"])
                       for value in protocol.cfg["numerical_scans"]["dt"]]
    else:
        coordinates = [("clip_x", float(value), "hard-clip", float(value))
                       for value in protocol.cfg["numerical_scans"]["clip_x"]]
        if protocol.cfg["numerical_scans"].get("include_unclipped", False):
            coordinates.append(("unclipped", None, "none", protocol.dynamics["clip_x"]))

    original = dict(protocol.dynamics)
    rows = []
    for label, value, boundary, clip_x in coordinates:
        protocol.dynamics.update(original)
        protocol.dynamics["boundary"] = boundary
        protocol.dynamics["clip_x"] = clip_x
        if label == "dt":
            protocol.dynamics["dt"] = value
        tag = f"{label}_{value}" if value is not None else label
        variant = make_variant(
            f"numerical_{tag}",
            definition["reservoirs"],
            definition["moment_basis"],
            definition["M"],
            definition["seed_policy"],
            definition["conditions"],
        )
        base = protocol.results_root / "numerical_scans" / args.scan / tag
        train_features = protocol.extract(variant, "train55k", base / "features_train55k")
        val_features = protocol.extract(variant, "val5k", base / "features_val5k")
        readout_dir = base / "readout"
        readout_dir.mkdir(parents=True, exist_ok=True)
        readout = readout_dir / "readout_weights.csv"
        run([
            protocol.compute["legacy_binary"],
            "--mode", "mnist-train-readout",
            "--out-dir", str(readout_dir),
            "--features-in", str(train_features),
            "--readout-out", str(readout),
            "--epochs", str(hp["epochs"]),
            "--batch-size", str(hp["batch_size"]),
            "--lr", str(hp["lr"]),
            "--l2", str(hp["l2"]),
            "--seed", str(hp["seed"]),
            "--output-dim", str(protocol.dataset["num_classes"]),
        ])
        eval_dir = base / "eval_val5k"
        run([
            protocol.compute["legacy_binary"],
            "--mode", "mnist-eval-feature-file",
            "--out-dir", str(eval_dir),
            "--features-in", str(val_features),
            "--readout-in", str(readout),
            "--output-dim", str(protocol.dataset["num_classes"]),
        ])
        summary = csv_eval_summary(eval_dir / "feature_file_eval_summary.csv")
        extract_summary = json.loads((base / "features_val5k" / "paper_v2_extract_summary.json").read_text())
        rows.append({
            "scan": args.scan,
            "coordinate": tag,
            "dt": protocol.dynamics["dt"],
            "boundary": boundary,
            "clip_x": clip_x,
            "clip_fraction": extract_summary["aggregate_clip_fraction"],
            **summary,
        })

    protocol.dynamics.update(original)
    out = protocol.results_root / "numerical_scans" / args.scan / "summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
