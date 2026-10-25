#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
MPI_NP=${MPI_NP:-4}
BIN=${BIN:-./build_mpi/thermo_cpp}
TRAIN_IMAGES=${TRAIN_IMAGES:-data/mnist/train-images-idx3-ubyte}
TRAIN_LABELS=${TRAIN_LABELS:-data/mnist/train-labels-idx1-ubyte}
MAX_IMAGES=${MAX_IMAGES:-2000}
M=${M:-32}
TF=${TF:-0.5}
THREADS=${THREADS:-8}

for kbt in 0.1 0.3 1.0; do
  for sk in 0.2 0.4 0.8; do
    for sw in 0.0 0.05 0.1; do
      tag="kBT${kbt}_sK${sk}_sW${sw}"
      out="scan_${tag}"
      echo "=== ${tag} ==="
      mpirun -np "$MPI_NP" --mca pml ob1 --mca btl self,vader,tcp \
        "$BIN" --mode mnist-extract-features \
        --out-dir "$out/features" \
        --mnist-images "$TRAIN_IMAGES" \
        --mnist-labels "$TRAIN_LABELS" \
        --max-images "$MAX_IMAGES" \
        --num-neurons 96 --input-dim 784 --output-dim 10 \
        --M "$M" --tf "$TF" --kBT "$kbt" --sK "$sk" --sW "$sw" \
        --threads "$THREADS" \
        --weights-out "$out/features/thermo_weights.bin"

      mpirun -np 1 --mca pml ob1 --mca btl self,vader,tcp \
        "$BIN" --mode mnist-train-readout \
        --out-dir "$out/readout" \
        --features-in "$out/features/features.csv" \
        --readout-out "$out/readout/readout_weights.csv" \
        --epochs 80 --batch-size 128 --lr 0.05 --l2 1e-4 --output-dim 10

      "$BIN" --mode mnist-eval-feature-file \
        --out-dir "$out/eval_feature_file" \
        --features-in "$out/features/features.csv" \
        --readout-in "$out/readout/readout_weights.csv" \
        --output-dim 10
    done
  done
done
