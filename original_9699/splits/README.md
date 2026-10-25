# Locked dataset splits

Generate the deterministic stratified splits before model selection:

```bash
python scripts/make_mnist_splits.py \
  --labels data/mnist/train-labels-idx1-ubyte \
  --train-out splits/mnist_train55k.csv \
  --val-out splits/mnist_val5k.csv \
  --val-size 5000 \
  --seed 20260609
```

Commit the resulting CSV files before running validation.  Their SHA256 values
are recorded in `artifacts/manifest.json` for the release.
