#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}

OUT=outputs_train_k_energy_v9_N256_train60000_from_v5K_klr001_ep60
rm -rf "$OUT"

mpirun -np 1 \
  --mca pml ob1 \
  --mca btl self,vader,tcp \
  ./build_cuda/thermo_cpp \
  --mode mnist-train-k-readout-energy \
  --out-dir "$OUT" \
  --mnist-images data/mnist/train-images-idx3-ubyte \
  --mnist-labels data/mnist/train-labels-idx1-ubyte \
  --max-images 60000 \
  --num-neurons 256 \
  --input-dim 784 \
  --output-dim 10 \
  --tf 1.0 \
  --kBT 0.1 \
  --sK 1.2 \
  --sW 0.1 \
  --weights-in ../thermo_cpp_openmp_mpi_v5/outputs_train_k_v5_N256_train60000_sW01_klr003_ep100/thermo_weights_trainable_k.bin \
  --weights-out "$OUT/thermo_weights_energy_trainable_k.bin" \
  --readout-out "$OUT/energy_surrogate_readout_weights.csv" \
  --epochs 60 \
  --batch-size 128 \
  --k-lr 0.001 \
  --f-lr 0.05 \
  --l2-k 1e-5 \
  --l2-f 1e-3 \
  --threads 8
