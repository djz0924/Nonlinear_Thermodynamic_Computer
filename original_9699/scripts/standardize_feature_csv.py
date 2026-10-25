#!/usr/bin/env python3
import argparse, json
import pandas as pd
from pathlib import Path
EPS = 1e-12


def main():
    ap = argparse.ArgumentParser(description='Column-wise z-score standardization for feature CSVs. Fit only on train, apply to test.')
    ap.add_argument('--train-in', required=True)
    ap.add_argument('--train-out', required=True)
    ap.add_argument('--stats-out', required=True)
    ap.add_argument('--test-in')
    ap.add_argument('--test-out')
    args = ap.parse_args()
    train = pd.read_csv(args.train_in)
    if 'index' not in train.columns or 'label' not in train.columns:
        raise RuntimeError('Expected header: index,label,f0,...')
    feat_cols = [c for c in train.columns if c not in ['index','label']]
    mu = train[feat_cols].mean()
    sig = train[feat_cols].std(ddof=0).mask(lambda x: x < EPS, 1.0)
    def transform(df):
        if list(df.columns) != list(train.columns):
            raise RuntimeError('Train/test headers mismatch')
        out = df.copy()
        out[feat_cols] = (out[feat_cols] - mu) / sig
        return out
    Path(args.train_out).parent.mkdir(parents=True, exist_ok=True)
    transform(train).to_csv(args.train_out, index=False)
    Path(args.stats_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.stats_out, 'w') as f:
        json.dump({'feature_dim': len(feat_cols), 'mean': mu.to_dict(), 'std': sig.to_dict()}, f)
    print(f'Wrote standardized train: {args.train_out}')
    print(f'Wrote stats: {args.stats_out}')
    print(f'Feature_dim={len(feat_cols)}')
    if args.test_in and args.test_out:
        test = pd.read_csv(args.test_in)
        Path(args.test_out).parent.mkdir(parents=True, exist_ok=True)
        transform(test).to_csv(args.test_out, index=False)
        print(f'Wrote standardized test: {args.test_out}')

if __name__ == '__main__':
    main()
