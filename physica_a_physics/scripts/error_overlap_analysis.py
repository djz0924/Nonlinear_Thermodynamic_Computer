import argparse
import pandas as pd
from pathlib import Path

LABEL_CANDIDATES = [
    "label", "true_label", "target", "y", "y_true", "truth", "gt"
]

PRED_CANDIDATES = [
    "pred", "prediction", "predicted", "pred_label", "predicted_label",
    "y_pred", "argmax", "class", "pred_class"
]

INDEX_CANDIDATES = [
    "index", "idx", "sample", "sample_id", "id"
]

def find_col(df, candidates):
    lower = {c.lower(): c for c in df.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    return None

def load_pred(path, name):
    df = pd.read_csv(path)

    idx_col = find_col(df, INDEX_CANDIDATES)
    label_col = find_col(df, LABEL_CANDIDATES)
    pred_col = find_col(df, PRED_CANDIDATES)

    print(f"\n[{name}] file = {path}")
    print(f"[{name}] columns = {df.columns.tolist()}")
    print(f"[{name}] detected index = {idx_col}")
    print(f"[{name}] detected label = {label_col}")
    print(f"[{name}] detected pred  = {pred_col}")

    if label_col is None:
        raise RuntimeError(f"Cannot find label column in {path}")

    if pred_col is None:
        raise RuntimeError(
            f"Cannot find prediction column in {path}. "
            f"Please inspect header and add it to PRED_CANDIDATES."
        )

    if idx_col is None:
        idx = pd.Series(range(len(df)), name="index")
    else:
        idx = df[idx_col].astype(int)

    out = pd.DataFrame({
        "index": idx.astype(int),
        "label": df[label_col].astype(int),
        "pred": df[pred_col].astype(int),
    })

    out["correct"] = out["label"] == out["pred"]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--model",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "PRED_CSV")
    )
    args = ap.parse_args()

    data = {}
    base_index = None
    labels = None

    for name, path in args.model:
        df = load_pred(path, name)

        if base_index is None:
            base_index = df["index"].reset_index(drop=True)
            labels = df["label"].reset_index(drop=True)
        else:
            if not df["index"].reset_index(drop=True).equals(base_index):
                raise RuntimeError(f"index mismatch for {name}")
            if not df["label"].reset_index(drop=True).equals(labels):
                raise RuntimeError(f"label mismatch for {name}")

        data[name] = df

    names = list(data.keys())

    rows = []
    wrong_sets = {}

    for name in names:
        correct = int(data[name]["correct"].sum())
        total = len(data[name])
        wrong = total - correct

        rows.append({
            "model": name,
            "correct": correct,
            "wrong": wrong,
            "accuracy": correct / total,
        })

        wrong_sets[name] = set(
            data[name].loc[~data[name]["correct"], "index"].tolist()
        )

    summary = pd.DataFrame(rows)

    overlaps = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = wrong_sets[a] & wrong_sets[b]
            union = wrong_sets[a] | wrong_sets[b]

            overlaps.append({
                "model_a": a,
                "model_b": b,
                "wrong_a": len(wrong_sets[a]),
                "wrong_b": len(wrong_sets[b]),
                "wrong_intersection": len(inter),
                "wrong_union": len(union),
                "jaccard_wrong": len(inter) / max(1, len(union)),
                "a_only_wrong": len(wrong_sets[a] - wrong_sets[b]),
                "b_only_wrong": len(wrong_sets[b] - wrong_sets[a]),
            })

    overlap_df = pd.DataFrame(overlaps)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary.to_csv(out_dir / "accuracy_summary.csv", index=False)
    overlap_df.to_csv(out_dir / "error_overlap.csv", index=False)

    print("\nAccuracy summary:")
    print(summary.to_string(index=False))

    print("\nError overlap:")
    print(overlap_df.to_string(index=False))

if __name__ == "__main__":
    main()
