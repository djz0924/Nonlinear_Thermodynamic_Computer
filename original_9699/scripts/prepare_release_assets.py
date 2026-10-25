#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a flat, hash-verified GitHub Release asset directory")
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.json"))
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("release_assets/paper-v2"))
    parser.add_argument("--include-optional", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    used_names: set[str] = set()
    checksum_lines: list[str] = []
    missing: list[str] = []

    for entry in manifest.get("files", []):
        if not entry.get("required", True) and not args.include_optional:
            continue
        source = (root / entry["path"]).resolve()
        if root not in source.parents and source != root:
            raise ValueError(f"Unsafe manifest path: {entry['path']}")
        if not source.exists():
            if entry.get("required", True):
                missing.append(entry["path"])
            continue
        name = source.name
        if name in used_names:
            raise RuntimeError(f"Release asset basename collision: {name}")
        used_names.add(name)
        actual = sha256(source)
        expected = entry.get("sha256", "").strip().lower()
        if not expected:
            raise RuntimeError(f"Manifest has no SHA256 for {entry['path']}; run finalize_manifest.py first")
        if actual != expected:
            raise RuntimeError(f"Manifest SHA256 mismatch for {entry['path']}: {actual} != {expected}")
        target = args.out_dir / name
        shutil.copy2(source, target)
        checksum_lines.append(f"{actual}  {name}")
        print(f"[asset] {target}")

    if missing:
        raise SystemExit("Missing required artifacts:\n" + "\n".join(missing))

    manifest_target = args.out_dir / args.manifest.name
    shutil.copy2(args.manifest, manifest_target)
    checksum_lines.append(f"{sha256(manifest_target)}  {manifest_target.name}")
    (args.out_dir / "SHA256SUMS.txt").write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(f"Prepared {len(checksum_lines)} release files in {args.out_dir}")


if __name__ == "__main__":
    main()
