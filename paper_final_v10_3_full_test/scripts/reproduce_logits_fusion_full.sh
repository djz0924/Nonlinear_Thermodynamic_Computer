#!/usr/bin/env bash
set -euo pipefail

echo "===== Equal-weight logits late fusion ====="

rm -rf repro_logits_equal_full

python scripts/logits_ensemble_eval.py \
  --out repro_logits_equal_full \
  --output-dim 10 \
  --model K1 \
    outputs_individual_reservoir_blocks_decorK/full/K1/features.csv \
    outputs_readout_individual_K1_l2f1e3/readout_weights.csv \
  --model K2 \
    outputs_individual_reservoir_blocks_decorK/full/K2/features.csv \
    outputs_readout_individual_K2_l2f1e3/readout_weights.csv \
  --model K3 \
    outputs_individual_reservoir_blocks_decorK/full/K3/features.csv \
    outputs_readout_individual_K3_l2f1e3/readout_weights.csv \
  --weights K1=0.3333333333,K2=0.3333333333,K3=0.3333333333

cat repro_logits_equal_full/logits_ensemble_summary.csv

echo "Expected: 9684/10000 = 96.84%"
