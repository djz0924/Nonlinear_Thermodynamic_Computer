#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
MPI_NP=${MPI_NP:-1}        # For one GPU, use 1. For multi-GPU, set MPI_NP to GPU count.
MCA="--mca pml ob1 --mca btl self,vader,tcp"
BIN=${BIN:-./build_cuda/thermo_cpp}
DATA=${DATA:-data/mnist}

COMMON=(--backend cuda --num-neurons 192 --input-dim 784 --output-dim 10 --M 64 --tf 1.0 --kBT 0.1 --sK 1.2 --sW 0.1 --threads ${OMP_NUM_THREADS})

mpirun -np ${MPI_NP} ${MCA} ${BIN} \
  --mode mnist-extract-features \
  --out-dir outputs_features_train_v4_gpu_60000_N192_sK12_kBT01_sW01 \
  --mnist-images ${DATA}/train-images-idx3-ubyte \
  --mnist-labels ${DATA}/train-labels-idx1-ubyte \
  --max-images 60000 \
  "${COMMON[@]}" \
  --weights-out outputs_features_train_v4_gpu_60000_N192_sK12_kBT01_sW01/thermo_weights.bin

mpirun -np 1 ${MCA} ${BIN} \
  --mode mnist-train-readout \
  --out-dir outputs_readout_v4_gpu_60000_N192_sK12_kBT01_sW01 \
  --features-in outputs_features_train_v4_gpu_60000_N192_sK12_kBT01_sW01/features.csv \
  --readout-out outputs_readout_v4_gpu_60000_N192_sK12_kBT01_sW01/readout_weights.csv \
  --epochs 150 --batch-size 128 --lr 0.05 --l2 1e-4 --output-dim 10

mpirun -np ${MPI_NP} ${MCA} ${BIN} \
  --mode mnist-eval-readout \
  --out-dir outputs_eval_test_v4_gpu_60000_N192_sK12_kBT01_sW01_M128_full \
  --mnist-images ${DATA}/t10k-images-idx3-ubyte \
  --mnist-labels ${DATA}/t10k-labels-idx1-ubyte \
  --max-images 10000 \
  --backend cuda --num-neurons 192 --input-dim 784 --output-dim 10 --M 128 --tf 1.0 --kBT 0.1 --threads ${OMP_NUM_THREADS} \
  --weights-in outputs_features_train_v4_gpu_60000_N192_sK12_kBT01_sW01/thermo_weights.bin \
  --readout-in outputs_readout_v4_gpu_60000_N192_sK12_kBT01_sW01/readout_weights.csv
