#!/usr/bin/env python3
"""Run the paper-v2 development/validation/lock/test protocol.

The official test stage is deliberately gated and writes a sentinel.  Model,
moment-basis, regularization, fusion, and operating-condition choices must be
made from development-train/validation outputs before the test stage is run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], cwd: Path = ROOT) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def capture(cmd: list[str], cwd: Path = ROOT) -> str:
    try:
        return subprocess.check_output(cmd, cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()
    except Exception as exc:
        return f"unavailable: {exc}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def csv_eval_summary(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise RuntimeError(f"Expected one summary row in {path}")
    row = rows[0]
    return {
        "count": int(row["count"]),
        "correct": int(row["correct"]),
        "accuracy": float(row["accuracy"]),
    }


def condition_string(conditions: list[dict]) -> str:
    return ";".join(
        ",".join(f"{key}={condition[key]}" for key in ("kBT", "tf", "J2", "J4"))
        for condition in conditions
    )


@dataclass(frozen=True)
class Variant:
    name: str
    reservoirs: tuple[str, ...]
    moment_basis: str
    M: int
    seed_policy: str
    conditions: tuple[tuple[tuple[str, float], ...], ...]

    def condition_dicts(self) -> list[dict]:
        return [dict(items) for items in self.conditions]


def make_variant(name: str, reservoirs: Iterable[str], basis: str, M: int, seed_policy: str, conditions: list[dict]) -> Variant:
    frozen_conditions = tuple(tuple((k, float(c[k])) for k in ("kBT", "tf", "J2", "J4")) for c in conditions)
    return Variant(name, tuple(reservoirs), basis, M, seed_policy, frozen_conditions)


class Protocol:
    def __init__(self, config_path: Path, dry_run: bool = False):
        self.config_path = config_path
        self.cfg = json.loads(config_path.read_text(encoding="utf-8"))
        self.dry_run = dry_run
        self.dataset = self.cfg["dataset"]
        self.compute = self.cfg["compute"]
        self.dynamics = self.cfg["dynamics"]
        self.reservoirs = {r["name"]: r for r in self.cfg["reservoirs"]}
        self.results_root = ROOT / "paper_v2_results" / self.cfg["experiment_name"]
        self.results_root.mkdir(parents=True, exist_ok=True)

    def execute(self, cmd: list[str]) -> None:
        if self.dry_run:
            print("DRY-RUN +", " ".join(cmd))
        else:
            run(cmd)

    def mpi_prefix(self) -> list[str]:
        ranks = int(self.compute["mpi_ranks"])
        if ranks == 1:
            return []
        return [
            "mpirun", "-np", str(ranks),
            "--mca", "pml", "ob1",
            "--mca", "btl", "self,vader,tcp",
        ]

    def weights_for(self, names: Iterable[str]) -> list[str]:
        paths = []
        for name in names:
            path = ROOT / self.reservoirs[name]["weights"]
            if not path.exists() and not self.dry_run:
                raise FileNotFoundError(f"Missing reservoir {name}: {path}. Run build_paper_reservoirs_v2.sh")
            paths.append(str(path))
        return paths

    def primary_conditions(self) -> list[dict]:
        return self.cfg["locked_primary_model"]["conditions"]

    def core_variants(self) -> list[Variant]:
        conditions = self.primary_conditions()
        M = int(self.dynamics["M"])
        seed_policy = self.dynamics["seed_policy"]
        variants: list[Variant] = []

        for name, reservoirs in self.cfg["reservoir_sets"].items():
            variants.append(make_variant(f"reservoir_{name}_raw124", reservoirs, "raw124", M, seed_policy, conditions))

        for basis in self.cfg["moment_bases"]:
            variants.append(make_variant(f"moment_{basis}_K1K2K3", ["K1", "K2", "K3"], basis, M, seed_policy, conditions))

        for name, control in self.cfg["sampling_controls"].items():
            variants.append(make_variant(
                f"sampling_{name}_raw124",
                control["reservoirs"],
                "raw124",
                int(control["M"]),
                control["seed_policy"],
                conditions,
            ))

        # Remove exact duplicates while preserving order.  The primary raw124
        # K1K2K3 entry appears in both reservoir and moment ablations.
        unique: dict[tuple, Variant] = {}
        for variant in variants:
            key = (variant.reservoirs, variant.moment_basis, variant.M, variant.seed_policy, variant.conditions)
            unique.setdefault(key, variant)
        return list(unique.values())

    def primary_variant(self) -> Variant:
        p = self.cfg["locked_primary_model"]
        reservoirs = self.cfg["reservoir_sets"][p["reservoir_set"]]
        return make_variant(
            "primary_raw124_K1K2K3",
            reservoirs,
            p["moment_basis"],
            int(self.dynamics["M"]),
            self.dynamics["seed_policy"],
            p["conditions"],
        )

    def split_spec(self, split: str) -> tuple[str, str, str | None]:
        if split == "train55k":
            return self.dataset["train_images"], self.dataset["train_labels"], self.dataset["train_indices"]
        if split == "val5k":
            return self.dataset["train_images"], self.dataset["train_labels"], self.dataset["validation_indices"]
        if split == "train60000":
            return self.dataset["train_images"], self.dataset["train_labels"], None
        if split == "test10000":
            return self.dataset["test_images"], self.dataset["test_labels"], None
        raise ValueError(split)

    def extract(self, variant: Variant, split: str, out_dir: Path) -> Path:
        images, labels, indices = self.split_spec(split)
        binary = self.compute["paper_v2_binary"]
        d = self.dynamics
        cmd = self.mpi_prefix() + [
            binary,
            "--mode", "extract-mnist",
            "--backend", self.compute["backend"],
            "--out-dir", str(out_dir),
            "--mnist-images", images,
            "--mnist-labels", labels,
            "--weights-list", ",".join(self.weights_for(variant.reservoirs)),
            "--conditions", condition_string(variant.condition_dicts()),
            "--moment-basis", variant.moment_basis,
            "--M", str(variant.M),
            "--num-neurons", str(d["N"]),
            "--input-dim", str(self.dataset["input_dim"]),
            "--output-dim", str(self.dataset["num_classes"]),
            "--J2", str(d["J2"]),
            "--J4", str(d["J4"]),
            "--mu", str(d["mu"]),
            "--kBT", str(d["kBT"]),
            "--dt", str(d["dt"]),
            "--tf", str(d["tf"]),
            "--x0", str(d["x0"]),
            "--boundary", d["boundary"],
            "--clip-x", str(d["clip_x"]),
            "--seed", str(d["seed"]),
            "--seed-policy", variant.seed_policy,
            "--threads", str(self.compute["omp_threads"]),
        ]
        if indices is not None:
            cmd += ["--indices-in", indices]
        self.execute(cmd)
        return out_dir / "features.csv"

    def select_readout(self, variant: Variant, train_features: Path, val_features: Path, out_dir: Path) -> Path:
        selection = self.cfg["readout_selection"]
        cmd = [
            sys.executable,
            "scripts/select_readout_on_validation.py",
            "--binary", self.compute["legacy_binary"],
            "--train-features", str(train_features),
            "--val-features", str(val_features),
            "--out-dir", str(out_dir),
            "--output-dim", str(self.dataset["num_classes"]),
            "--l2-grid", ",".join(str(x) for x in selection["l2_grid"]),
            "--lr-grid", ",".join(str(x) for x in selection["lr_grid"]),
            "--epochs-grid", ",".join(str(x) for x in selection["epochs_grid"]),
            "--seeds", ",".join(str(x) for x in selection["seeds"]),
            "--batch-size", str(selection["batch_size"]),
        ]
        self.execute(cmd)
        return out_dir / "best_readout.json"

    def validate_variants(self, variants: list[Variant]) -> None:
        for variant in variants:
            base = self.results_root / "validation" / variant.name
            train_features = self.extract(variant, "train55k", base / "features_train55k")
            val_features = self.extract(variant, "val5k", base / "features_val5k")
            self.select_readout(variant, train_features, val_features, base / "readout_selection")

    def validation_paths_for_reservoir(self, name: str) -> tuple[Path, Path]:
        variant_name = f"reservoir_{name}_raw124"
        base = self.results_root / "validation" / variant_name
        features = base / "features_val5k" / "features.csv"
        readout = base / "readout_selection" / "selected_readout.csv"
        if not features.exists() or not readout.exists():
            raise FileNotFoundError(
                f"Missing validation outputs for {name}. Run --stage validate-matrix first: {base}"
            )
        return features, readout

    def fit_fusion_validation(self) -> Path:
        out = ROOT / "artifacts" / "fusion" / "validation_fusion.json"
        cmd = [sys.executable, "scripts/logits_fusion_fit.py"]
        for name in ("K1", "K2", "K3"):
            features, readout = self.validation_paths_for_reservoir(name)
            cmd += ["--model", name, str(features), str(readout)]
        cmd += ["--out", str(out)]
        self.execute(cmd)
        return out

    def validate_split_integrity(self) -> None:
        def load_split(path: Path) -> list[int]:
            with path.open(newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                if "index" not in (reader.fieldnames or []):
                    raise RuntimeError(f"Split has no index column: {path}")
                values = [int(row["index"]) for row in reader]
            if len(values) != len(set(values)):
                raise RuntimeError(f"Split contains duplicate indices: {path}")
            return values

        train_path = ROOT / self.dataset["train_indices"]
        val_path = ROOT / self.dataset["validation_indices"]
        train = load_split(train_path)
        validation = load_split(val_path)
        train_set = set(train)
        val_set = set(validation)
        if train_set & val_set:
            raise RuntimeError("Development-train and validation splits overlap")
        expected = set(range(60000))
        if train_set | val_set != expected:
            raise RuntimeError("Development split does not cover exactly indices 0..59999")
        if len(validation) != 5000 or len(train) != 55000:
            raise RuntimeError("Expected a 55,000/5,000 development split")

    def collect_environment(self) -> dict:
        return {
            "git_commit": capture(["git", "rev-parse", "HEAD"]),
            "git_status": capture(["git", "status", "--short"]),
            "cuda_version": capture(["nvcc", "--version"]),
            "gpu": capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
            "compiler": capture(["c++", "--version"]),
            "cmake_version": capture(["cmake", "--version"]),
            "mpi_version": capture(["mpirun", "--version"]),
            "python_version": sys.version,
            "operating_system": platform.platform(),
        }

    def verify_lock_integrity(self, lock: dict) -> None:
        expected_config = lock.get("config_sha256")
        actual_config = sha256(self.config_path)
        if expected_config != actual_config:
            raise RuntimeError(
                f"Configuration changed after locking: {actual_config} != {expected_config}"
            )
        for name, item in lock.get("weights", {}).items():
            path = ROOT / item["path"]
            if not path.exists():
                raise FileNotFoundError(f"Locked reservoir is missing: {name}: {path}")
            actual = sha256(path)
            if actual != item["sha256"]:
                raise RuntimeError(f"Locked reservoir changed: {name}: {actual} != {item['sha256']}")
        for name, item in lock.get("variants", {}).items():
            readout = item.get("readout", {})
            if "readout" not in readout or "readout_sha256" not in readout:
                raise RuntimeError(f"Locked variant has no readout hash: {name}")
            path = Path(readout["readout"])
            if not path.is_absolute():
                path = ROOT / path
            if not path.exists():
                raise FileNotFoundError(f"Locked validation readout is missing: {name}: {path}")
            actual = sha256(path)
            if actual != readout["readout_sha256"]:
                raise RuntimeError(
                    f"Locked validation readout changed: {name}: {actual} != {readout['readout_sha256']}"
                )
        fusion = lock.get("fusion")
        if fusion:
            path = ROOT / fusion["path"]
            if not path.exists():
                raise FileNotFoundError(f"Locked fusion fit is missing: {path}")
            actual = sha256(path)
            if actual != fusion["sha256"]:
                raise RuntimeError(f"Locked fusion fit changed: {actual} != {fusion['sha256']}")
        for name, item in lock.get("splits", {}).items():
            path = ROOT / item["path"]
            if not path.exists():
                raise FileNotFoundError(f"Locked split is missing: {name}: {path}")
            actual = sha256(path)
            if actual != item["sha256"]:
                raise RuntimeError(f"Locked split changed: {name}: {actual} != {item['sha256']}")

    def lock(self) -> Path:
        self.validate_split_integrity()
        environment = self.collect_environment()
        reproducibility = self.cfg.get("reproducibility", {})
        if reproducibility.get("require_clean_git_at_lock", False):
            status = environment.get("git_status", "")
            commit = environment.get("git_commit", "")
            if status:
                raise RuntimeError(
                    "Git working tree is not clean. Commit the code and split files "
                    "before locking. git status --short:\n" + status
                )
            if not commit or commit.startswith("unavailable:"):
                raise RuntimeError("A committed Git revision is required before locking")

        fusion_fit = ROOT / "artifacts" / "fusion" / "validation_fusion.json"
        if not fusion_fit.exists():
            raise FileNotFoundError(
                "Validation-fitted fusion parameters are missing. Run --stage fit-fusion before locking."
            )

        variants = self.core_variants()
        locked_variants = {}
        for variant in variants:
            best_path = self.results_root / "validation" / variant.name / "readout_selection" / "best_readout.json"
            if not best_path.exists():
                raise FileNotFoundError(f"Missing validation selection: {best_path}")
            selected_readout = best_path.parent / "selected_readout.csv"
            if not selected_readout.exists():
                raise FileNotFoundError(f"Selected validation readout is missing: {selected_readout}")
            readout_lock = json.loads(best_path.read_text(encoding="utf-8"))
            readout_lock["readout"] = str(selected_readout.relative_to(ROOT))
            readout_lock["readout_sha256"] = sha256(selected_readout)
            locked_variants[variant.name] = {
                "definition": {
                    "reservoirs": list(variant.reservoirs),
                    "moment_basis": variant.moment_basis,
                    "M": variant.M,
                    "seed_policy": variant.seed_policy,
                    "conditions": variant.condition_dicts(),
                },
                "readout": readout_lock,
            }

        primary = self.primary_variant()
        # Locate the equivalent validation variant by definition, not display name.
        primary_entry = None
        for name, entry in locked_variants.items():
            definition = entry["definition"]
            if (
                definition["reservoirs"] == list(primary.reservoirs)
                and definition["moment_basis"] == primary.moment_basis
                and definition["M"] == primary.M
                and definition["seed_policy"] == primary.seed_policy
                and definition["conditions"] == primary.condition_dicts()
            ):
                primary_entry = name
                break
        if primary_entry is None:
            raise RuntimeError("Primary model was not included in validation results")

        weights = {}
        for name, reservoir in self.reservoirs.items():
            path = ROOT / reservoir["weights"]
            weights[name] = {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
                "provenance": reservoir,
            }

        split_hashes = {}
        for split_name, key in [("train55k", "train_indices"), ("validation5k", "validation_indices")]:
            path = ROOT / self.dataset[key]
            if not path.exists():
                raise FileNotFoundError(f"Missing locked split: {path}")
            split_hashes[split_name] = {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }

        lock = {
            "schema_version": 2,
            "locked_at_utc": datetime.now(timezone.utc).isoformat(),
            "test_evaluated": False,
            "config_path": str(self.config_path.relative_to(ROOT)),
            "config_sha256": sha256(self.config_path),
            "environment": environment,
            "dynamics": self.dynamics,
            "dataset": self.dataset,
            "weights": weights,
            "splits": split_hashes,
            "fusion": {
                "path": str(fusion_fit.relative_to(ROOT)),
                "sha256": sha256(fusion_fit),
                "fit": json.loads(fusion_fit.read_text(encoding="utf-8")),
            },
            "variants": locked_variants,
            "primary_variant_key": primary_entry,
            "policy": {
                "all_model_and_hyperparameter_selection": "development_train_and_validation_only",
                "official_test": "run once after this lock file is written",
            },
        }
        path = ROOT / "artifacts" / "locked_hyperparameters.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
        print(f"Locked protocol written to {path}")
        return path

    def test_primary(self, confirm: bool, force: bool = False) -> None:
        if not confirm:
            raise RuntimeError("Official test is gated. Re-run with --confirm-test-once after reviewing the lock file.")
        lock_path = ROOT / "artifacts" / "locked_hyperparameters.json"
        if not lock_path.exists():
            raise FileNotFoundError("Lock file is missing. Run --stage lock first.")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.verify_lock_integrity(lock)
        sentinel = ROOT / "artifacts" / "TEST_EVALUATED.json"
        other_sentinel = ROOT / "artifacts" / "TEST_MATRIX_EVALUATED.json"
        if (sentinel.exists() or other_sentinel.exists()) and not force:
            existing = sentinel if sentinel.exists() else other_sentinel
            raise RuntimeError(f"An official test sentinel already exists: {existing}. Refusing repeated evaluation.")
        if not self.dry_run:
            sentinel.parent.mkdir(parents=True, exist_ok=True)
            sentinel.write_text(json.dumps({
                "status": "started",
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "locked_hyperparameters_sha256": sha256(lock_path),
            }, indent=2) + "\n", encoding="utf-8")

        primary_key = lock["primary_variant_key"]
        entry = lock["variants"][primary_key]
        definition = entry["definition"]
        variant = make_variant(
            "locked_primary",
            definition["reservoirs"],
            definition["moment_basis"],
            definition["M"],
            definition["seed_policy"],
            definition["conditions"],
        )
        hp = entry["readout"]

        base = self.results_root / "official_test" / "locked_primary"
        train_features = self.extract(variant, "train60000", base / "features_train60000")
        test_features = self.extract(variant, "test10000", base / "features_test10000")

        readout_dir = base / "final_readout"
        readout_dir.mkdir(parents=True, exist_ok=True)
        readout = readout_dir / "readout_weights.csv"
        self.execute([
            self.compute["legacy_binary"],
            "--mode", "mnist-train-readout",
            "--out-dir", str(readout_dir),
            "--features-in", str(train_features),
            "--readout-out", str(readout),
            "--epochs", str(hp["epochs"]),
            "--batch-size", str(hp["batch_size"]),
            "--lr", str(hp["lr"]),
            "--l2", str(hp["l2"]),
            "--seed", str(hp["seed"]),
            "--output-dim", str(self.dataset["num_classes"]),
        ])
        eval_dir = base / "eval_test10000"
        self.execute([
            self.compute["legacy_binary"],
            "--mode", "mnist-eval-feature-file",
            "--out-dir", str(eval_dir),
            "--features-in", str(test_features),
            "--readout-in", str(readout),
            "--output-dim", str(self.dataset["num_classes"]),
        ])

        if self.dry_run:
            return
        summary = csv_eval_summary(eval_dir / "feature_file_eval_summary.csv")
        final_readout = ROOT / "artifacts" / "readouts" / "final_readout.csv"
        final_predictions = ROOT / "artifacts" / "predictions" / "final_test_predictions.csv"
        final_readout.parent.mkdir(parents=True, exist_ok=True)
        final_predictions.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(readout, final_readout)
        shutil.copy2(eval_dir / "feature_file_predictions.csv", final_predictions)

        sentinel_data = {
            "status": "completed",
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "locked_hyperparameters_sha256": sha256(lock_path),
            "test_images_sha256": sha256(ROOT / self.dataset["test_images"]),
            "test_labels_sha256": sha256(ROOT / self.dataset["test_labels"]),
            "result": summary,
            "readout_sha256": sha256(final_readout),
            "predictions_sha256": sha256(final_predictions),
        }
        sentinel.write_text(json.dumps(sentinel_data, indent=2) + "\n", encoding="utf-8")
        # The lock file is immutable after selection.  Test metadata is written
        # only to the sentinel so its recorded SHA256 continues to identify the
        # exact pre-test lock.
        print(json.dumps(sentinel_data, indent=2))

    def test_matrix(self, confirm: bool, force: bool = False) -> None:
        if not confirm:
            raise RuntimeError("Official test matrix is gated. Re-run with --confirm-test-once after reviewing the lock file.")
        lock_path = ROOT / "artifacts" / "locked_hyperparameters.json"
        if not lock_path.exists():
            raise FileNotFoundError("Lock file is missing. Run --stage lock first.")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.verify_lock_integrity(lock)
        sentinel = ROOT / "artifacts" / "TEST_MATRIX_EVALUATED.json"
        other_sentinel = ROOT / "artifacts" / "TEST_EVALUATED.json"
        if (sentinel.exists() or other_sentinel.exists()) and not force:
            existing = sentinel if sentinel.exists() else other_sentinel
            raise RuntimeError(f"An official test sentinel already exists: {existing}")
        if not self.dry_run:
            sentinel.parent.mkdir(parents=True, exist_ok=True)
            sentinel.write_text(json.dumps({
                "status": "started",
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "locked_hyperparameters_sha256": sha256(lock_path),
            }, indent=2) + "\n", encoding="utf-8")

        rows = []
        for key, entry in lock["variants"].items():
            definition = entry["definition"]
            hp = entry["readout"]
            variant = make_variant(
                key,
                definition["reservoirs"],
                definition["moment_basis"],
                definition["M"],
                definition["seed_policy"],
                definition["conditions"],
            )
            base = self.results_root / "official_test_matrix" / key
            train_features = self.extract(variant, "train60000", base / "features_train60000")
            test_features = self.extract(variant, "test10000", base / "features_test10000")
            readout_dir = base / "final_readout"
            readout_dir.mkdir(parents=True, exist_ok=True)
            readout = readout_dir / "readout_weights.csv"
            self.execute([
                self.compute["legacy_binary"],
                "--mode", "mnist-train-readout",
                "--out-dir", str(readout_dir),
                "--features-in", str(train_features),
                "--readout-out", str(readout),
                "--epochs", str(hp["epochs"]),
                "--batch-size", str(hp["batch_size"]),
                "--lr", str(hp["lr"]),
                "--l2", str(hp["l2"]),
                "--seed", str(hp["seed"]),
                "--output-dim", str(self.dataset["num_classes"]),
            ])
            eval_dir = base / "eval_test10000"
            self.execute([
                self.compute["legacy_binary"],
                "--mode", "mnist-eval-feature-file",
                "--out-dir", str(eval_dir),
                "--features-in", str(test_features),
                "--readout-in", str(readout),
                "--output-dim", str(self.dataset["num_classes"]),
            ])
            if not self.dry_run:
                summary = csv_eval_summary(eval_dir / "feature_file_eval_summary.csv")
                rows.append({
                    "variant": key,
                    "reservoirs": "+".join(definition["reservoirs"]),
                    "moment_basis": definition["moment_basis"],
                    "M": definition["M"],
                    **summary,
                    "features": str(test_features),
                    "readout": str(readout),
                    "predictions": str(eval_dir / "feature_file_predictions.csv"),
                })

        if self.dry_run:
            return
        matrix_dir = ROOT / "artifacts" / "test_matrix"
        matrix_dir.mkdir(parents=True, exist_ok=True)
        summary_path = matrix_dir / "test_matrix_summary.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        primary_key = lock["primary_variant_key"]
        primary = next(row for row in rows if row["variant"] == primary_key)
        final_readout = ROOT / "artifacts" / "readouts" / "final_readout.csv"
        final_predictions = ROOT / "artifacts" / "predictions" / "final_test_predictions.csv"
        final_readout.parent.mkdir(parents=True, exist_ok=True)
        final_predictions.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(primary["readout"], final_readout)
        shutil.copy2(primary["predictions"], final_predictions)

        # Fair fusion control: all local and feature-level readouts in this
        # comparison remain the models trained on development-train only.  The
        # fusion parameters were fitted on validation before the lock.
        def find_key(reservoirs: list[str], basis: str = "raw124") -> str:
            for candidate, item in lock["variants"].items():
                definition = item["definition"]
                if definition["reservoirs"] == reservoirs and definition["moment_basis"] == basis:
                    return candidate
            raise RuntimeError(f"Locked variant not found: reservoirs={reservoirs}, basis={basis}")

        fusion_dir = ROOT / "artifacts" / "fusion" / "test"
        fusion_dir.mkdir(parents=True, exist_ok=True)
        fusion_command = [
            sys.executable,
            "scripts/logits_fusion_eval.py",
            "--fit", str(ROOT / lock["fusion"]["path"]),
        ]
        row_by_variant = {row["variant"]: row for row in rows}
        for name in ("K1", "K2", "K3"):
            key = find_key([name])
            selected_readout = Path(lock["variants"][key]["readout"]["readout"])
            if not selected_readout.is_absolute():
                selected_readout = ROOT / selected_readout
            fusion_command += [
                "--model", name,
                row_by_variant[key]["features"],
                str(selected_readout),
            ]
        fusion_command += ["--out-dir", str(fusion_dir)]
        self.execute(fusion_command)

        primary_selected_readout = Path(lock["variants"][primary_key]["readout"]["readout"])
        if not primary_selected_readout.is_absolute():
            primary_selected_readout = ROOT / primary_selected_readout
        frozen_feature_dir = fusion_dir / "feature_level_55k_frozen"
        self.execute([
            self.compute["legacy_binary"],
            "--mode", "mnist-eval-feature-file",
            "--out-dir", str(frozen_feature_dir),
            "--features-in", row_by_variant[primary_key]["features"],
            "--readout-in", str(primary_selected_readout),
            "--output-dim", str(self.dataset["num_classes"]),
        ])
        frozen_summary = csv_eval_summary(frozen_feature_dir / "feature_file_eval_summary.csv")
        frozen_predictions = fusion_dir / "feature_level_55k_frozen_predictions.csv"
        shutil.copy2(frozen_feature_dir / "feature_file_predictions.csv", frozen_predictions)

        fusion_summary_path = fusion_dir / "fusion_eval_summary.csv"
        with fusion_summary_path.open(newline="", encoding="utf-8") as handle:
            fusion_rows = list(csv.DictReader(handle))
        fusion_rows.append({
            "method": "feature_level_55k_frozen",
            "count": frozen_summary["count"],
            "correct": frozen_summary["correct"],
            "accuracy": frozen_summary["accuracy"],
            "nll": "",
        })
        fusion_rows.append({
            "method": "feature_level_60k_retrained_primary",
            "count": primary["count"],
            "correct": primary["correct"],
            "accuracy": primary["accuracy"],
            "nll": "",
        })
        with fusion_summary_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["method", "count", "correct", "accuracy", "nll"])
            writer.writeheader()
            writer.writerows(fusion_rows)

        sentinel_data = {
            "status": "completed",
            "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
            "locked_hyperparameters_sha256": sha256(lock_path),
            "test_images_sha256": sha256(ROOT / self.dataset["test_images"]),
            "test_labels_sha256": sha256(ROOT / self.dataset["test_labels"]),
            "variants": len(rows),
            "summary": str(summary_path.relative_to(ROOT)),
            "summary_sha256": sha256(summary_path),
            "final_readout_sha256": sha256(final_readout),
            "final_predictions_sha256": sha256(final_predictions),
            "fusion_fit_sha256": lock["fusion"]["sha256"],
            "fusion_summary": str(fusion_summary_path.relative_to(ROOT)),
            "fusion_summary_sha256": sha256(fusion_summary_path),
            "primary_result": {
                "variant": primary_key,
                "count": primary["count"],
                "correct": primary["correct"],
                "accuracy": primary["accuracy"],
            },
        }
        sentinel.write_text(json.dumps(sentinel_data, indent=2) + "\n", encoding="utf-8")
        # Keep the lock immutable; the sentinel records the outcome and hashes.
        print(json.dumps(sentinel_data, indent=2))

    def scans(self, scan_type: str) -> None:
        primary = self.primary_variant()
        values = self.cfg["nonequilibrium_scans"][scan_type]
        base_condition = self.primary_conditions()[0].copy()
        for value in values:
            condition = base_condition.copy()
            condition[scan_type] = value
            variant = make_variant(
                f"scan_{scan_type}_{value}",
                primary.reservoirs,
                primary.moment_basis,
                primary.M,
                primary.seed_policy,
                [condition],
            )
            base = self.results_root / "scans" / scan_type / str(value)
            train_features = self.extract(variant, "train55k", base / "features_train55k")
            val_features = self.extract(variant, "val5k", base / "features_val5k")
            # Use the locked primary readout hyperparameters rather than selecting
            # separate hyperparameters for every scan coordinate.
            lock_path = ROOT / "artifacts" / "locked_hyperparameters.json"
            if not lock_path.exists():
                raise FileNotFoundError("Run validation and lock before scans")
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            self.verify_lock_integrity(lock)
            hp = lock["variants"][lock["primary_variant_key"]]["readout"]
            readout_dir = base / "readout"
            readout_dir.mkdir(parents=True, exist_ok=True)
            readout = readout_dir / "readout_weights.csv"
            self.execute([
                self.compute["legacy_binary"],
                "--mode", "mnist-train-readout",
                "--out-dir", str(readout_dir),
                "--features-in", str(train_features),
                "--readout-out", str(readout),
                "--epochs", str(hp["epochs"]),
                "--batch-size", str(hp["batch_size"]),
                "--lr", str(hp["lr"]),
                "--l2", str(hp["l2"]),
                "--seed", str(hp["seed"]),
                "--output-dim", str(self.dataset["num_classes"]),
            ])
            self.execute([
                self.compute["legacy_binary"],
                "--mode", "mnist-eval-feature-file",
                "--out-dir", str(base / "eval_val5k"),
                "--features-in", str(val_features),
                "--readout-in", str(readout),
                "--output-dim", str(self.dataset["num_classes"]),
            ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "paper_v2.json")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["validate-primary", "validate-matrix", "fit-fusion", "lock", "test-primary", "test-matrix", "scan-tf", "scan-kBT"],
    )
    parser.add_argument("--confirm-test-once", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    protocol = Protocol(args.config.resolve(), dry_run=args.dry_run)
    if args.stage == "validate-primary":
        protocol.validate_variants([protocol.primary_variant()])
    elif args.stage == "validate-matrix":
        protocol.validate_variants(protocol.core_variants())
    elif args.stage == "fit-fusion":
        protocol.fit_fusion_validation()
    elif args.stage == "lock":
        protocol.lock()
    elif args.stage == "test-primary":
        protocol.test_primary(args.confirm_test_once, force=args.force)
    elif args.stage == "test-matrix":
        protocol.test_matrix(args.confirm_test_once, force=args.force)
    elif args.stage == "scan-tf":
        protocol.scans("tf")
    elif args.stage == "scan-kBT":
        protocol.scans("kBT")


if __name__ == "__main__":
    main()
