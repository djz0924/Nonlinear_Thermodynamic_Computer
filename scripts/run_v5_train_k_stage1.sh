#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export THERMO_CUDA_DEVICE=${THERMO_CUDA_DEVICE:-0}

BIN=${BIN:-./build_cuda/thermo_cpp}
MPI="mpirun -np 1 --mca pml ob1 --mca btl self,vader,tcp"

N=${N:-256}
MAX_TRAIN=${MAX_TRAIN:-10000}
MAX_TEST=${MAX_TEST:-2000}
EPOCHS=${EPOCHS:-20}
KLR=${KLR:-0.003}
FLR=${FLR:-0.05}
L2K=${L2K:-1e-5}
L2F=${L2F:-1e-4}
SK=${SK:-1.2}
SW=${SW:-0.0}
KBT=${KBT:-0.1}
MTEST=${MTEST:-128}
TAG="N${N}_train${MAX_TRAIN}_sK${SK}_kBT${KBT}_sW${SW}_e${EPOCHS}_klr${KLR}"
OUT_TRAIN="outputs_train_k_v5_${TAG}"
OUT_EVAL="outputs_eval_train_k_v5_${TAG}_M${MTEST}_test${MAX_TEST}"

rm -rf "$OUT_TRAIN"
$MPI "$BIN" \
  --mode mnist-train-k-readout \
  --out-dir "$OUT_TRAIN" \
  --mnist-images data/mnist/train-images-idx3-ubyte \
  --mnist-labels data/mnist/train-labels-idx1-ubyte \
  --max-images "$MAX_TRAIN" \
  --num-neurons "$N" \
  --input-dim 784 \
  --output-dim 10 \
  --kBT "$KBT" \
  --sK "$SK" \
  --sW "$SW" \
  --epochs "$EPOCHS" \
  --batch-size 128 \
  --k-lr "$KLR" \
  --f-lr "$FLR" \
  --l2-k "$L2K" \
  --l2-f "$L2F" \
  --weights-out "$OUT_TRAIN/thermo_weights_trainable_k.bin" \
  --readout-out "$OUT_TRAIN/readout_weights.csv"

rm -rf "$OUT_EVAL"
$MPI "$BIN" \
  --backend cuda \
  --mode mnist-eval-readout \
  --out-dir "$OUT_EVAL" \
  --mnist-images data/mnist/t10k-images-idx3-ubyte \
  --mnist-labels data/mnist/t10k-labels-idx1-ubyte \
  --max-images "$MAX_TEST" \
  --num-neurons "$N" \
  --input-dim 784 \
  --output-dim 10 \
  --M "$MTEST" \
  --tf 1.0 \
  --kBT "$KBT" \
  --threads 8 \
  --weights-in "$OUT_TRAIN/thermo_weights_trainable_k.bin" \
  --readout-in "$OUT_TRAIN/readout_weights.csv"
