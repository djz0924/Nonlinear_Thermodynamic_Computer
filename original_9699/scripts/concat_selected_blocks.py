import argparse
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("inputs", nargs="+")
    args = ap.parse_args()

    dfs = [pd.read_csv(p) for p in args.inputs]

    index0 = dfs[0]["index"].reset_index(drop=True)
    label0 = dfs[0]["label"].reset_index(drop=True)

    parts = []
    for p, df in zip(args.inputs, dfs):
        if "index" not in df.columns or "label" not in df.columns:
            raise RuntimeError(f"{p} must have index,label,f0,...")

        idx = df["index"].reset_index(drop=True)
        lab = df["label"].reset_index(drop=True)

        if not idx.equals(index0):
            raise RuntimeError(f"index mismatch: {p}")
        if not lab.equals(label0):
            raise RuntimeError(f"label mismatch: {p}")

        parts.append(df.drop(columns=["index", "label"]).reset_index(drop=True))

    X = pd.concat(parts, axis=1)
    X.columns = [f"f{i}" for i in range(X.shape[1])]

    out = pd.concat(
        [pd.DataFrame({"index": index0, "label": label0}), X],
        axis=1
    )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f"Wrote {args.out}")
    print(f"Samples={len(out)} Feature_dim={X.shape[1]}")

if __name__ == "__main__":
    main()
