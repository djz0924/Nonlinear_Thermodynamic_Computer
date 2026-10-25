#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

COLUMN_RE = re.compile(r"^r(?P<reservoir>\d+)_c0_(?P<channel>ex1|ex2|ex4)_(?P<node>\d+)$")
RESERVOIR_NAMES = {0: "K1", 1: "K2", 2: "K3"}


def read_eval(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise RuntimeError(f"Expected one row in {path}")
    row = rows[0]
    return {
        "count": int(row["count"]),
        "correct": int(row["correct"]),
        "accuracy": float(row["accuracy"]),
    }


def summarize_features(path: Path, chunksize: int = 256) -> list[dict]:
    header = list(pd.read_csv(path, nrows=0).columns)
    groups: dict[tuple[int, str], list[str]] = {}
    for column in header:
        match = COLUMN_RE.match(column)
        if match:
            key = (int(match.group("reservoir")), match.group("channel"))
            groups.setdefault(key, []).append(column)

    expected = {(r, ch) for r in range(3) for ch in ("ex1", "ex2", "ex4")}
    missing = expected.difference(groups)
    if missing:
        raise RuntimeError(f"Missing feature groups in {path}: {sorted(missing)}")

    usecols = [column for columns in groups.values() for column in columns]
    accum = {
        r: {
            "elements": 0,
            "m1_sum": 0.0,
            "m1_abs_sum": 0.0,
            "m1_sq_sum": 0.0,
            "m2_sum": 0.0,
            "m4_sum": 0.0,
        }
        for r in range(3)
    }

    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
        for r in range(3):
            x1 = chunk[groups[(r, "ex1")]].to_numpy(dtype="float64", copy=False)
            x2 = chunk[groups[(r, "ex2")]].to_numpy(dtype="float64", copy=False)
            x4 = chunk[groups[(r, "ex4")]].to_numpy(dtype="float64", copy=False)
            a = accum[r]
            a["elements"] += x1.size
            a["m1_sum"] += float(x1.sum())
            a["m1_abs_sum"] += float(abs(x1).sum())
            a["m1_sq_sum"] += float((x1 * x1).sum())
            a["m2_sum"] += float(x2.sum())
            a["m4_sum"] += float(x4.sum())

    rows = []
    for r, a in accum.items():
        n = a["elements"]
        rows.append({
            "reservoir": RESERVOIR_NAMES[r],
            "mean_m1": a["m1_sum"] / n,
            "mean_abs_m1": a["m1_abs_sum"] / n,
            "rms_m1": math.sqrt(a["m1_sq_sum"] / n),
            "mean_m2": a["m2_sum"] / n,
            "mean_m4": a["m4_sum"] / n,
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_accuracy(rows: list[dict], xkey: str, path_stem: Path, logx: bool) -> None:
    rows = sorted(rows, key=lambda row: float(row[xkey]))
    x = [float(row[xkey]) for row in rows]
    y = [100.0 * float(row["accuracy"]) for row in rows]
    plt.figure(figsize=(6.2, 4.2))
    plt.plot(x, y, marker="o")
    if logx:
        plt.xscale("log")
    plt.xlabel(r"$t_f$" if xkey == "tf" else r"$k_B T$")
    plt.ylabel("Test accuracy (%)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path_stem.with_suffix(".png"), dpi=300)
    plt.savefig(path_stem.with_suffix(".pdf"))
    plt.close()


def plot_moment(rows: list[dict], xkey: str, metric: str, path_stem: Path, logx: bool) -> None:
    plt.figure(figsize=(6.2, 4.2))
    for reservoir in ("K1", "K2", "K3"):
        selected = sorted(
            [row for row in rows if row["reservoir"] == reservoir],
            key=lambda row: float(row[xkey]),
        )
        x = [float(row[xkey]) for row in selected]
        y = [float(row[metric]) for row in selected]
        plt.plot(x, y, marker="o", label=reservoir)
    if logx:
        plt.xscale("log")
    plt.xlabel(r"$t_f$" if xkey == "tf" else r"$k_B T$")
    labels = {
        "rms_m1": r"RMS $m_1$",
        "mean_m2": r"Mean $m_2$",
        "mean_m4": r"Mean $m_4$",
    }
    plt.ylabel(labels[metric])
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path_stem.with_suffix(".png"), dpi=300)
    plt.savefig(path_stem.with_suffix(".pdf"))
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("paper_60k10k/scans"))
    parser.add_argument("--chunksize", type=int, default=256)
    args = parser.parse_args()

    condition_root = args.root / "conditions"
    output_root = args.root / "summaries"
    output_root.mkdir(parents=True, exist_ok=True)

    accuracy_rows: list[dict] = []
    moment_rows: list[dict] = []

    for directory in sorted(condition_root.glob("kBT_*_tf_*")):
        condition_path = directory / "condition.json"
        eval_path = directory / "eval_test10000" / "feature_file_eval_summary.csv"
        features_path = directory / "features_test10000" / "features.csv"
        extract_path = directory / "features_test10000" / "paper_v2_extract_summary.json"
        if not all(path.is_file() for path in (condition_path, eval_path, features_path, extract_path)):
            print(f"SKIP incomplete coordinate: {directory}")
            continue

        condition = json.loads(condition_path.read_text(encoding="utf-8"))
        evaluation = read_eval(eval_path)
        extraction = json.loads(extract_path.read_text(encoding="utf-8"))
        base = {
            "kBT": float(condition["kBT"]),
            "tf": float(condition["tf"]),
            **evaluation,
            "clip_fraction": float(extraction["aggregate_clip_fraction"]),
            "elapsed_test_sec": float(extraction["elapsed_sec"]),
            "directory": str(directory),
        }
        accuracy_rows.append(base)

        print(f"Summarizing moments: kBT={base['kBT']} tf={base['tf']}")
        for moment in summarize_features(features_path, args.chunksize):
            moment_rows.append({
                "kBT": base["kBT"],
                "tf": base["tf"],
                **moment,
            })

    accuracy_rows.sort(key=lambda row: (row["kBT"], row["tf"]))
    moment_rows.sort(key=lambda row: (row["kBT"], row["tf"], row["reservoir"]))
    write_csv(output_root / "all_condition_accuracy.csv", accuracy_rows)
    write_csv(output_root / "all_condition_moments.csv", moment_rows)

    tf_accuracy = [row for row in accuracy_rows if math.isclose(row["kBT"], 0.1)]
    kbt_accuracy = [row for row in accuracy_rows if math.isclose(row["tf"], 1.0)]
    tf_moments = [row for row in moment_rows if math.isclose(row["kBT"], 0.1)]
    kbt_moments = [row for row in moment_rows if math.isclose(row["tf"], 1.0)]

    write_csv(output_root / "tf_scan_accuracy.csv", sorted(tf_accuracy, key=lambda row: row["tf"]))
    write_csv(output_root / "kBT_scan_accuracy.csv", sorted(kbt_accuracy, key=lambda row: row["kBT"]))
    write_csv(output_root / "tf_scan_moments.csv", sorted(tf_moments, key=lambda row: (row["tf"], row["reservoir"])))
    write_csv(output_root / "kBT_scan_moments.csv", sorted(kbt_moments, key=lambda row: (row["kBT"], row["reservoir"])))

    if tf_accuracy:
        plot_accuracy(tf_accuracy, "tf", output_root / "tf_accuracy", logx=True)
        for metric in ("rms_m1", "mean_m2", "mean_m4"):
            plot_moment(tf_moments, "tf", metric, output_root / f"tf_{metric}", logx=True)
    if kbt_accuracy:
        plot_accuracy(kbt_accuracy, "kBT", output_root / "kBT_accuracy", logx=False)
        for metric in ("rms_m1", "mean_m2", "mean_m4"):
            plot_moment(kbt_moments, "kBT", metric, output_root / f"kBT_{metric}", logx=False)

    print(f"Wrote scan summaries and figures to: {output_root.resolve()}")


if __name__ == "__main__":
    main()
