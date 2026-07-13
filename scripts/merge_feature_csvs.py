#!/usr/bin/env python3
import argparse
import pandas as pd
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description='Merge feature CSVs horizontally while preserving index,label and rebuilding f0.. headers.')
    ap.add_argument('--out', required=True)
    ap.add_argument('inputs', nargs='+')
    args = ap.parse_args()

    dfs = [pd.read_csv(p) for p in args.inputs]
    for i, df in enumerate(dfs):
        if 'index' not in df.columns or 'label' not in df.columns:
            raise RuntimeError(f'{args.inputs[i]} must contain columns: index,label,f0,...')

    index0 = dfs[0]['index'].reset_index(drop=True)
    label0 = dfs[0]['label'].reset_index(drop=True)
    parts = []
    for i, df in enumerate(dfs):
        if not df['index'].reset_index(drop=True).equals(index0):
            raise RuntimeError(f'index mismatch in {args.inputs[i]}')
        if not df['label'].reset_index(drop=True).equals(label0):
            raise RuntimeError(f'label mismatch in {args.inputs[i]}')
        parts.append(df.drop(columns=['index', 'label']).reset_index(drop=True))
    X = pd.concat(parts, axis=1)
    X.columns = [f'f{i}' for i in range(X.shape[1])]
    out = pd.concat([pd.DataFrame({'index': index0, 'label': label0}), X], axis=1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f'Wrote {args.out}')
    print(f'Samples={len(out)} Feature_dim={X.shape[1]}')
    print('Header prefix:', ','.join(out.columns[:8]))

if __name__ == '__main__':
    main()
