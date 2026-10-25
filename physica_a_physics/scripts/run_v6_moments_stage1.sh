#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export THERMO_CUDA_DEVICE=${THERMO_CUDA_DEVICE:-0}

MPI_OPTS=(--mca pml ob1 --mca btl self,vader,tcp)
BIN=./build_cuda/thermo_cpp

BEST_K=outputs_train_k_v5_N256_train60000_sW01_klr003_ep100/thermo_weights_trainable_k.bin

# V6 first experiment: reuse best V5 K, extract [mean, variance] features, train readout, evaluate test2000.
rm -rf outputs_features_moments_v6_K_N256_train60000_M128
mpirun -np 1 "${MPI_OPTS[@]}" "$BIN" \
  --backend cuda \
  --mode mnist-extract-features-moments \
  --out-dir outputs_features_moments_v6_K_N256_train60000_M128 \
  --mnist-images data/mnist/train-images-idx3-ubyte \
  --mnist-labels data/mnist/train-labels-idx1-ubyte \
  --max-images 60000 \
  --num-neurons 256 \
  --input-dim 784 \
  --output-dim 10 \
  --M 128 \
  --tf 1.0 \
  --kBT 0.1 \
  --sK 1.2 \
  --sW 0.1 \
  --threads 8 \
  --weights-in "$BEST_K"

rm -rf outputs_readout_moments_v6_K_N256_train60000_M128_l2f1e4
mpirun -np 1 "${MPI_OPTS[@]}" "$BIN" \
  --mode mnist-train-readout \
  --out-dir outputs_readout_moments_v6_K_N256_train60000_M128_l2f1e4 \
  --features-in outputs_features_moments_v6_K_N256_train60000_M128/features.csv \
  --readout-out outputs_readout_moments_v6_K_N256_train60000_M128_l2f1e4/readout_weights.csv \
  --epochs 150 \
  --batch-size 128 \
  --lr 0.05 \
  --l2 1e-4 \
  --output-dim 10

rm -rf outputs_eval_moments_v6_K_N256_train60000_M128_l2f1e4_M128_test2000
mpirun -np 1 "${MPI_OPTS[@]}" "$BIN" \
  --backend cuda \
  --mode mnist-eval-readout-moments \
  --out-dir outputs_eval_moments_v6_K_N256_train60000_M128_l2f1e4_M128_test2000 \
  --mnist-images data/mnist/t10k-images-idx3-ubyte \
  --mnist-labels data/mnist/t10k-labels-idx1-ubyte \
  --max-images 2000 \
  --num-neurons 256 \
  --input-dim 784 \
  --output-dim 10 \
  --M 128 \
  --tf 1.0 \
  --kBT 0.1 \
  --threads 8 \
  --weights-in "$BEST_K" \
  --readout-in outputs_readout_moments_v6_K_N256_train60000_M128_l2f1e4/readout_weights.csv
