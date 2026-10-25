import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def load_features(path):
    df = pd.read_csv(path)
    if "index" not in df.columns or "label" not in df.columns:
        raise RuntimeError(f"{path} must have columns: index,label,f0,...")

    X = df.drop(columns=["index", "label"]).to_numpy(dtype=np.float64)
    index = df["index"].to_numpy(dtype=np.int64)
    label = df["label"].to_numpy(dtype=np.int64)
    return index, label, X


def pick_section_by_count(sec_counts, target_count, prefer_keywords):
    candidates = [s for s, c in sec_counts.items() if c == target_count]
    if not candidates:
        return None

    lowered = {str(s).lower(): s for s in candidates}
    for kw in prefer_keywords:
        for low, orig in lowered.items():
            if kw in low:
                return orig

    return candidates[0]



def section_to_matrix(df, sec_name, output_dim, feature_dim):
    sub = df[df["section"] == sec_name].copy()

    sub["i_num"] = pd.to_numeric(sub["i"], errors="coerce")
    sub["j_num"] = pd.to_numeric(sub["j"], errors="coerce")
    sub["value_num"] = pd.to_numeric(sub["value"], errors="coerce")

    sub = sub.dropna(subset=["i_num", "j_num", "value_num"])

    if len(sub) != output_dim * feature_dim:
        raise RuntimeError(
            f"Section {sec_name} has {len(sub)} valid matrix rows, "
            f"expected {output_dim * feature_dim}"
        )

    i_vals = sub["i_num"].astype(int)
    j_vals = sub["j_num"].astype(int)

    max_i = int(i_vals.max())
    max_j = int(j_vals.max())

    W = np.zeros((output_dim, feature_dim), dtype=np.float64)

    # Normal orientation: i = output class, j = feature index
    if max_i < output_dim and max_j < feature_dim:
        for i, j, v in zip(i_vals, j_vals, sub["value_num"]):
            W[int(i), int(j)] = float(v)
        return W

    # Transposed orientation: i = feature index, j = output class
    if max_i < feature_dim and max_j < output_dim:
        for i, j, v in zip(i_vals, j_vals, sub["value_num"]):
            W[int(j), int(i)] = float(v)
        return W

    raise RuntimeError(
        f"Cannot infer W orientation for section={sec_name}, "
        f"max_i={max_i}, max_j={max_j}, "
        f"output_dim={output_dim}, feature_dim={feature_dim}"
    )


def section_to_vector(df, sec_name, length):
    sub = df[df["section"] == sec_name].copy()

    sub["i_num"] = pd.to_numeric(sub["i"], errors="coerce")
    sub["j_num"] = pd.to_numeric(sub["j"], errors="coerce")
    sub["value_num"] = pd.to_numeric(sub["value"], errors="coerce")

    sub = sub.dropna(subset=["value_num"])

    v = np.zeros(length, dtype=np.float64)

    # Most long-format vectors use i,value and leave j empty.
    valid_i = sub.dropna(subset=["i_num"])
    if len(valid_i) >= length:
        valid_i = valid_i.copy()
        valid_i["i_int"] = valid_i["i_num"].astype(int)
        valid_i = valid_i[(valid_i["i_int"] >= 0) & (valid_i["i_int"] < length)]

        if len(valid_i) >= length:
            valid_i = valid_i.drop_duplicates(subset=["i_int"], keep="last")
            for r in valid_i.itertuples(index=False):
                v[int(r.i_int)] = float(r.value_num)
            return v

    # Fallback: some formats use j,value.
    valid_j = sub.dropna(subset=["j_num"])
    if len(valid_j) >= length:
        valid_j = valid_j.copy()
        valid_j["j_int"] = valid_j["j_num"].astype(int)
        valid_j = valid_j[(valid_j["j_int"] >= 0) & (valid_j["j_int"] < length)]

        if len(valid_j) >= length:
            valid_j = valid_j.drop_duplicates(subset=["j_int"], keep="last")
            for r in valid_j.itertuples(index=False):
                v[int(r.j_int)] = float(r.value_num)
            return v

    # Last fallback: row order.
    vals = sub["value_num"].to_numpy(dtype=np.float64)
    if len(vals) >= length:
        return vals[:length].copy()

    raise RuntimeError(
        f"Cannot parse vector section={sec_name}; "
        f"valid values={len(vals)}, expected length={length}"
    )


def load_long_readout(path, feature_dim, output_dim):
    df = pd.read_csv(path)

    required = {"section", "i", "j", "value"}
    if not required.issubset(df.columns):
        return None

    sec_counts = df.groupby("section").size().to_dict()

    print(f"\nReadout file: {path}")
    print("Sections:")
    for k, v in sorted(sec_counts.items(), key=lambda x: str(x[0])):
        print(f"  {k}: {v}")

    w_sec = pick_section_by_count(
        sec_counts,
        output_dim * feature_dim,
        ["weight", "weights", "readout_w", "w"]
    )

    b_sec = pick_section_by_count(
        sec_counts,
        output_dim,
        ["bias", "readout_b", "b"]
    )

    mean_sec = pick_section_by_count(
        sec_counts,
        feature_dim,
        ["mean", "mu", "center"]
    )

    std_sec = pick_section_by_count(
        sec_counts,
        feature_dim,
        ["std", "sigma", "scale"]
    )

    if w_sec is None:
        raise RuntimeError(
            f"Cannot find W section with count={output_dim * feature_dim} in {path}"
        )

    W = section_to_matrix(df, w_sec, output_dim, feature_dim)

    if b_sec is not None:
        b = section_to_vector(df, b_sec, output_dim)
    else:
        b = np.zeros(output_dim, dtype=np.float64)

    mean = None
    std = None

    if mean_sec is not None and std_sec is not None and mean_sec != std_sec:
        mean = section_to_vector(df, mean_sec, feature_dim)
        std = section_to_vector(df, std_sec, feature_dim)
        std = np.where(np.abs(std) < 1e-12, 1.0, std)

    print(f"Detected W section    = {w_sec}")
    print(f"Detected bias section = {b_sec}")
    print(f"Detected mean section = {mean_sec}")
    print(f"Detected std section  = {std_sec}")

    return W, b, mean, std


def load_dense_readout(path, feature_dim, output_dim):
    df = pd.read_csv(path)
    num = df.apply(pd.to_numeric, errors="coerce")
    num = num.dropna(axis=1, how="all")
    arr = num.to_numpy(dtype=np.float64)
    arr = arr[~np.isnan(arr).all(axis=1)]
    arr = np.nan_to_num(arr, nan=0.0)

    if arr.shape[0] == output_dim:
        if arr.shape[1] == feature_dim + 2:
            b = arr[:, 1]
            W = arr[:, 2:]
        elif arr.shape[1] == feature_dim + 1:
            b = arr[:, 0]
            W = arr[:, 1:]
        elif arr.shape[1] == feature_dim:
            b = np.zeros(output_dim)
            W = arr
        else:
            raise RuntimeError(f"Cannot parse dense readout shape={arr.shape}")
        return W, b, None, None

    if arr.shape[1] == output_dim:
        if arr.shape[0] == feature_dim + 1:
            b = arr[0, :]
            W = arr[1:, :].T
        elif arr.shape[0] == feature_dim:
            b = np.zeros(output_dim)
            W = arr.T
        else:
            raise RuntimeError(f"Cannot parse dense readout shape={arr.shape}")
        return W, b, None, None

    raise RuntimeError(
        f"Cannot parse readout weights: {path}\n"
        f"numeric shape={arr.shape}, feature_dim={feature_dim}, output_dim={output_dim}\n"
        f"columns={df.columns.tolist()}"
    )


def load_readout(path, feature_dim, output_dim):
    long_parsed = load_long_readout(path, feature_dim, output_dim)
    if long_parsed is not None:
        return long_parsed
    return load_dense_readout(path, feature_dim, output_dim)


def parse_weights_string(s, names):
    if s is None or s == "" or s == "equal":
        return np.ones(len(names), dtype=np.float64) / len(names)

    vals = {}
    for item in s.split(","):
        k, v = item.split("=")
        vals[k.strip()] = float(v)

    w = np.array([vals.get(n, 0.0) for n in names], dtype=np.float64)
    if np.sum(w) <= 0:
        raise RuntimeError("Sum of weights must be positive")
    return w / np.sum(w)


def simplex_grid(n, step):
    m = int(round(1.0 / step))
    out = []

    def rec(prefix, remain, depth):
        if depth == n - 1:
            out.append(prefix + [remain])
            return
        for v in range(remain + 1):
            rec(prefix + [v], remain - v, depth + 1)

    rec([], m, 0)
    return [np.array(x, dtype=np.float64) / m for x in out]


def eval_logits(index, label, logits, out_dir, weights, names, per_model):
    pred = np.argmax(logits, axis=1)
    correct = pred == label

    total = len(label)
    ncorrect = int(np.sum(correct))
    acc = ncorrect / total

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "index": index,
        "label": label,
        "predicted": pred,
        "correct": correct.astype(int),
    }).to_csv(out_dir / "logits_ensemble_predictions.csv", index=False)

    pd.DataFrame([{
        "samples": total,
        "correct": ncorrect,
        "wrong": total - ncorrect,
        "accuracy": acc,
    }]).to_csv(out_dir / "logits_ensemble_summary.csv", index=False)

    pd.DataFrame(per_model).to_csv(out_dir / "per_model_summary.csv", index=False)

    weights_dict = {name: float(w) for name, w in zip(names, weights)}
    with open(out_dir / "weights.json", "w") as f:
        json.dump(weights_dict, f, indent=2)

    print("\nLogits ensemble evaluation complete.")
    print(f"Samples  = {total}")
    print(f"Correct  = {ncorrect}")
    print(f"Accuracy = {acc:.6f}")
    print("Weights  =", weights_dict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--output-dim", type=int, required=True)
    ap.add_argument(
        "--model",
        nargs=3,
        action="append",
        required=True,
        metavar=("NAME", "FEATURES_CSV", "READOUT_CSV")
    )
    ap.add_argument("--weights", default="equal")
    ap.add_argument("--weights-file", default=None)
    ap.add_argument("--grid-search", action="store_true")
    ap.add_argument("--grid-step", type=float, default=0.05)
    args = ap.parse_args()

    names = [m[0] for m in args.model]

    logits_list = []
    index0 = None
    label0 = None
    per_model = []

    for name, feat_path, readout_path in args.model:
        index, label, X = load_features(feat_path)

        if index0 is None:
            index0 = index
            label0 = label
        else:
            if not np.array_equal(index, index0):
                raise RuntimeError(f"index mismatch for {name}")
            if not np.array_equal(label, label0):
                raise RuntimeError(f"label mismatch for {name}")

        feature_dim = X.shape[1]
        W, b, mean, std = load_readout(readout_path, feature_dim, args.output_dim)

        if mean is not None and std is not None:
            X_use = (X - mean.reshape(1, -1)) / std.reshape(1, -1)
        else:
            X_use = X

        logits = X_use @ W.T + b.reshape(1, -1)
        logits_list.append(logits)

        pred = np.argmax(logits, axis=1)
        correct = int(np.sum(pred == label))
        total = len(label)

        per_model.append({
            "model": name,
            "feature_dim": feature_dim,
            "correct": correct,
            "wrong": total - correct,
            "accuracy": correct / total,
        })

        print(f"\n{name}: feature_dim={feature_dim}, correct={correct}/{total}, acc={correct/total:.6f}")

    L = np.stack(logits_list, axis=0)

    if args.weights_file:
        with open(args.weights_file, "r") as f:
            d = json.load(f)
        weights = np.array([float(d[n]) for n in names], dtype=np.float64)
        weights = weights / np.sum(weights)
    else:
        weights = parse_weights_string(args.weights, names)

    if args.grid_search:
        best_correct = -1
        best_acc = -1.0
        best_w = None

        for w in simplex_grid(len(names), args.grid_step):
            logits = np.tensordot(w, L, axes=(0, 0))
            pred = np.argmax(logits, axis=1)
            correct = int(np.sum(pred == label0))
            acc = correct / len(label0)

            if correct > best_correct:
                best_correct = correct
                best_acc = acc
                best_w = w

        weights = best_w
        print("\nGrid-search best:")
        print(f"  correct={best_correct}/{len(label0)}")
        print(f"  accuracy={best_acc:.6f}")
        print(f"  weights={dict(zip(names, weights.tolist()))}")

    ens_logits = np.tensordot(weights, L, axes=(0, 0))
    eval_logits(index0, label0, ens_logits, args.out, weights, names, per_model)


if __name__ == "__main__":
    main()
