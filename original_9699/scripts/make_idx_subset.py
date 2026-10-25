#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import struct
from pathlib import Path


def read_indices(path: Path) -> list[int]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "index" not in (reader.fieldnames or []):
            raise ValueError(f"{path} must contain an index column")
        return [int(row["index"]) for row in reader]


def main() -> None:
    p = argparse.ArgumentParser(description="Write an IDX image/label subset in the specified index order")
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--indices", type=Path, required=True)
    p.add_argument("--images-out", type=Path, required=True)
    p.add_argument("--labels-out", type=Path, required=True)
    args = p.parse_args()

    with args.images.open("rb") as f:
        magic, count, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError("Invalid image IDX magic")
        image_bytes = f.read()
    with args.labels.open("rb") as f:
        lmagic, lcount = struct.unpack(">II", f.read(8))
        if lmagic != 2049 or lcount != count:
            raise ValueError("Invalid label IDX or image/label count mismatch")
        label_bytes = f.read()

    stride = rows * cols
    if len(image_bytes) != count * stride or len(label_bytes) != count:
        raise ValueError("IDX payload length mismatch")

    indices = read_indices(args.indices)
    if len(indices) != len(set(indices)):
        raise ValueError("Duplicate indices")
    if any(i < 0 or i >= count for i in indices):
        raise ValueError("Index outside source dataset")

    args.images_out.parent.mkdir(parents=True, exist_ok=True)
    args.labels_out.parent.mkdir(parents=True, exist_ok=True)
    with args.images_out.open("wb") as f:
        f.write(struct.pack(">IIII", 2051, len(indices), rows, cols))
        for i in indices:
            f.write(image_bytes[i * stride : (i + 1) * stride])
    with args.labels_out.open("wb") as f:
        f.write(struct.pack(">II", 2049, len(indices)))
        f.write(bytes(label_bytes[i] for i in indices))
    print(f"Wrote {len(indices)} samples")


if __name__ == "__main__":
    main()
