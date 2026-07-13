#!/usr/bin/env bash
set -euo pipefail

# V10-general response spectrum: multi-reservoir / multi-condition thermodynamic features.
# Run from thermo_cpp_openmp_mpi_general.
# Assumes:
#   data/mnist -> MNIST IDX directory
#   baselines/current_best -> v9 current best baseline
#   K2/K3 have already been trained or will be trained by this script.

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
unset THERMO_CUDA_DEVICE

MPI="mpirun -np ${NP:-4} --mca pml ob1 --mca btl self,vader,tcp"
MPI1="mpirun -np 1 --mca pml ob1 --mca btl self,vader,tcp"
BIN=./build_cuda/thermo_cpp

K1=baselines/current_best/thermo_weights_energy_trainable_k.bin
K2=outputs_train_k_energy_general_K2_klr0005_ep80/thermo_weights_energy_trainable_k.bin
K3=outputs_train_k_energy_general_K3_klr002_ep40/thermo_weights_energy_trainable_k.bin

# Train K2/K3 if missing.
if [[ ! -f "$K2" ]]; then
  rm -rf outputs_train_k_energy_general_K2_klr0005_ep80
  $MPI1 $BIN \
    --mode mnist-train-k-readout-energy \
    --out-dir outputs_train_k_energy_general_K2_klr0005_ep80 \
    --mnist-images data/mnist/train-images-idx3-ubyte \
    --mnist-labels data/mnist/train-labels-idx1-ubyte \
    --max-images 60000 \
    --num-neurons 256 --input-dim 784 --output-dim 10 \
    --tf 1.0 --kBT 0.1 --sK 1.2 --sW 0.1 \
    --weights-in "$K1" \
    --weights-out "$K2" \
    --readout-out outputs_train_k_energy_general_K2_klr0005_ep80/energy_surrogate_readout_weights.csv \
    --epochs 80 --batch-size 128 --k-lr 0.0005 --f-lr 0.05 --l2-k 1e-5 --l2-f 1e-3 \
    --threads "$OMP_NUM_THREADS"
fi

if [[ ! -f "$K3" ]]; then
  rm -rf outputs_train_k_energy_general_K3_klr002_ep40
  $MPI1 $BIN \
    --mode mnist-train-k-readout-energy \
    --out-dir outputs_train_k_energy_general_K3_klr002_ep40 \
    --mnist-images data/mnist/train-images-idx3-ubyte \
    --mnist-labels data/mnist/train-labels-idx1-ubyte \
    --max-images 60000 \
    --num-neurons 256 --input-dim 784 --output-dim 10 \
    --tf 1.0 --kBT 0.1 --sK 1.2 --sW 0.1 \
    --weights-in "$K1" \
    --weights-out "$K3" \
    --readout-out outputs_train_k_energy_general_K3_klr002_ep40/energy_surrogate_readout_weights.csv \
    --epochs 40 --batch-size 128 --k-lr 0.002 --f-lr 0.05 --l2-k 1e-5 --l2-f 1e-3 \
    --threads "$OMP_NUM_THREADS"
fi

WEIGHTS_LIST="$K1,$K2,$K3"
COND="kBT=0.1,tf=1.0,J4=1.0"

# Train response-spectrum features: R=3, C=1, feature_dim=3*256*3*1=2304.
rm -rf outputs_features_response_spectrum_K1K2K3_C1_train60000_M128_4gpu
$MPI $BIN \
  --backend cuda \
  --mode mnist-extract-response-spectrum \
  --out-dir outputs_features_response_spectrum_K1K2K3_C1_train60000_M128_4gpu \
  --mnist-images data/mnist/train-images-idx3-ubyte \
  --mnist-labels data/mnist/train-labels-idx1-ubyte \
  --max-images 60000 \
  --num-neurons 256 --input-dim 784 --output-dim 10 \
  --M 128 --tf 1.0 --kBT 0.1 --threads "$OMP_NUM_THREADS" \
  --weights-list "$WEIGHTS_LIST" \
  --conditions "$COND"

# Readout training.
rm -rf outputs_readout_response_spectrum_K1K2K3_C1_l2f1e3
$MPI1 $BIN \
  --mode mnist-train-readout \
  --out-dir outputs_readout_response_spectrum_K1K2K3_C1_l2f1e3 \
  --features-in outputs_features_response_spectrum_K1K2K3_C1_train60000_M128_4gpu/features.csv \
  --readout-out outputs_readout_response_spectrum_K1K2K3_C1_l2f1e3/readout_weights.csv \
  --epochs 150 --batch-size 128 --lr 0.05 --l2 1e-3 --output-dim 10

# Test2000 response-spectrum features.
rm -rf outputs_features_response_spectrum_K1K2K3_C1_test2000_M128_4gpu
$MPI $BIN \
  --backend cuda \
  --mode mnist-extract-response-spectrum \
  --out-dir outputs_features_response_spectrum_K1K2K3_C1_test2000_M128_4gpu \
  --mnist-images data/mnist/t10k-images-idx3-ubyte \
  --mnist-labels data/mnist/t10k-labels-idx1-ubyte \
  --max-images 2000 \
  --num-neurons 256 --input-dim 784 --output-dim 10 \
  --M 128 --tf 1.0 --kBT 0.1 --threads "$OMP_NUM_THREADS" \
  --weights-list "$WEIGHTS_LIST" \
  --conditions "$COND"

rm -rf outputs_eval_feature_file_response_spectrum_K1K2K3_C1_l2f1e3_test2000
$MPI1 $BIN \
  --mode mnist-eval-feature-file \
  --out-dir outputs_eval_feature_file_response_spectrum_K1K2K3_C1_l2f1e3_test2000 \
  --features-in outputs_features_response_spectrum_K1K2K3_C1_test2000_M128_4gpu/features.csv \
  --readout-in outputs_readout_response_spectrum_K1K2K3_C1_l2f1e3/readout_weights.csv \
  --output-dim 10
