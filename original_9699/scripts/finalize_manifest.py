#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description="Populate the release manifest from locked local artifacts")
    p.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.json"))
    p.add_argument("--lock", type=Path, default=Path("artifacts/locked_hyperparameters.json"))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--base-url", default=None)
    p.add_argument("--url-prefix", default="")
    args = p.parse_args()

    root = args.root.resolve()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    lock = json.loads(args.lock.read_text(encoding="utf-8"))
    manifest["software_environment"] = lock.get("environment", manifest.get("software_environment", {}))
    manifest["locked_experiment"].update(lock.get("dynamics", {}))
    manifest["locked_experiment"]["config"] = lock.get("config_path", manifest["locked_experiment"].get("config"))
    manifest["locked_experiment"]["config_sha256"] = lock.get("config_sha256")
    if args.base_url is not None:
        manifest.setdefault("release", {})["base_url"] = args.base_url

    missing_required = []
    for entry in manifest.get("files", []):
        path = (root / entry["path"]).resolve()
        if root not in path.parents and path != root:
            raise ValueError(f"Unsafe manifest path: {entry['path']}")
        if path.exists():
            entry["sha256"] = sha256(path)
            entry["bytes"] = path.stat().st_size
            if not entry.get("url"):
                if args.url_prefix:
                    entry["url"] = args.url_prefix.rstrip("/") + "/" + path.name
                elif args.base_url is not None:
                    # GitHub Release assets are flat; use each artifact basename
                    # as the URL relative to release.base_url.
                    entry["url"] = path.name
        elif entry.get("required", True):
            missing_required.append(entry["path"])

    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Updated {args.manifest}")
    if missing_required:
        raise SystemExit("Required release artifacts are still missing:\n" + "\n".join(missing_required))


if __name__ == "__main__":
    main()
