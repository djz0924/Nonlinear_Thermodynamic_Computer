#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
unset THERMO_CUDA_DEVICE

KFILE="../thermo_cpp_openmp_mpi_v5/outputs_train_k_v5_N256_train60000_sW01_klr003_ep100/thermo_weights_trainable_k.bin"
NRANKS=${NRANKS:-2}

rm -rf outputs_features_energy_v8_K_N256_train60000_M128_${NRANKS}gpu
mpirun -np ${NRANKS} --mca pml ob1 --mca btl self,vader,tcp ./build_cuda/thermo_cpp \
  --backend cuda --mode mnist-extract-features-energy \
  --out-dir outputs_features_energy_v8_K_N256_train60000_M128_${NRANKS}gpu \
  --mnist-images data/mnist/train-images-idx3-ubyte \
  --mnist-labels data/mnist/train-labels-idx1-ubyte \
  --max-images 60000 --num-neurons 256 --input-dim 784 --output-dim 10 \
  --M 128 --tf 1.0 --kBT 0.1 --sK 1.2 --sW 0.1 --threads 8 \
  --weights-in "$KFILE"
