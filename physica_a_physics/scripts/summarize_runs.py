#!/usr/bin/env python3
import csv
import glob
import os
import sys

paths = sys.argv[1:] or glob.glob("outputs_eval*/mnist_eval_readout_summary.csv")
rows = []
for p in paths:
    try:
        with open(p, newline="") as f:
            r = list(csv.DictReader(f))
            if not r:
                continue
            d = r[0]
            rows.append((float(d.get("accuracy", 0.0)), int(float(d.get("correct", 0))), int(float(d.get("count", 0))), d.get("num_neurons", ""), d.get("M", ""), d.get("backend", ""), os.path.dirname(p)))
    except Exception as e:
        print(f"skip {p}: {e}", file=sys.stderr)

rows.sort(reverse=True)
print("accuracy,correct,count,N,M,backend,dir")
for acc, corr, count, N, M, backend, d in rows:
    print(f"{acc:.6f},{corr},{count},{N},{M},{backend},{d}")
