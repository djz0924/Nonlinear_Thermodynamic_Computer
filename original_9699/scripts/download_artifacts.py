#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urljoin, urlparse
import requests
from tqdm import tqdm


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_target(root: Path, relative: str) -> Path:
    target = (root / relative).resolve()
    root = root.resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Unsafe artifact path: {relative}")
    return target


def resolve_url(base_url: str, entry_url: str) -> str:
    if not entry_url:
        return ""
    parsed = urlparse(entry_url)
    if parsed.scheme:
        return entry_url
    if not base_url:
        return entry_url
    return urljoin(base_url.rstrip("/") + "/", entry_url.lstrip("/"))


def download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with temp.open("wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=target.name) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))
    os.replace(temp, target)


def main() -> None:
    p = argparse.ArgumentParser(description="Download and verify paper-v2 GitHub Release artifacts")
    p.add_argument("--manifest", type=Path, default=Path("artifacts/manifest.json"))
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--base-url", default=None)
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--include-optional", action="store_true")
    args = p.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    base_url = args.base_url if args.base_url is not None else manifest.get("release", {}).get("base_url", "")
    failures = []

    for entry in manifest.get("files", []):
        required = bool(entry.get("required", True))
        if not required and not args.include_optional:
            continue
        target = safe_target(args.root, entry["path"])
        expected = entry.get("sha256", "").lower().strip()
        url = resolve_url(base_url, entry.get("url", ""))
        if required and not expected:
            failures.append(f"No SHA256 configured for required artifact: {entry['name']}")
            continue

        if target.exists():
            actual = sha256(target)
            if expected and actual != expected:
                failures.append(f"SHA256 mismatch: {target}: {actual} != {expected}")
                continue
            print(f"[verified] {target} sha256={actual}")
            continue

        if args.verify_only:
            failures.append(f"Missing: {target}")
            continue
        if not url:
            if required:
                failures.append(f"No URL configured for required artifact: {entry['name']}")
            else:
                print(f"[skip optional] {entry['name']}: no URL")
            continue
        parsed = urlparse(url)
        if parsed.scheme not in {"https", "http"}:
            failures.append(f"Unsupported URL scheme for {entry['name']}: {url}")
            continue

        download(url, target)
        actual = sha256(target)
        if expected and actual != expected:
            target.unlink(missing_ok=True)
            failures.append(f"SHA256 mismatch after download: {target}")
        else:
            print(f"[downloaded] {target} sha256={actual}")

    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
