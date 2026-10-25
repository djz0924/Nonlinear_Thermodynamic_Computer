import argparse
import pandas as pd
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--num-neurons", type=int, default=256)
    ap.add_argument("--names", default="K1,K2,K3")
    args = ap.parse_args()

    names = [x.strip() for x in args.names.split(",") if x.strip()]
    df = pd.read_csv(args.features)

    if "index" not in df.columns or "label" not in df.columns:
        raise RuntimeError("Expected CSV header: index,label,f0,...")

    X = df.drop(columns=["index", "label"])
    block_dim = 3 * args.num_neurons
    expected_dim = block_dim * len(names)

    if X.shape[1] != expected_dim:
        raise RuntimeError(
            f"Feature dim mismatch: got {X.shape[1]}, expected {expected_dim}"
        )

    root = Path(args.out_root)
    root.mkdir(parents=True, exist_ok=True)

    for i, name in enumerate(names):
        start = i * block_dim
        end = (i + 1) * block_dim

        out = pd.concat(
            [
                df[["index", "label"]].reset_index(drop=True),
                X.iloc[:, start:end].reset_index(drop=True)
            ],
            axis=1
        )

        out.columns = ["index", "label"] + [f"f{j}" for j in range(block_dim)]

        out_dir = root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "features.csv"
        out.to_csv(out_path, index=False)

        print(f"Wrote {out_path}")
        print(f"  samples={len(out)} feature_dim={block_dim}")

if __name__ == "__main__":
    main()
