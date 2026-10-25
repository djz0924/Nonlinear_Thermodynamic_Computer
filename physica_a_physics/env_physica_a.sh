
set -euo pipefail

cd /home/llm/Physica_A/Nonlinear_Thermodynamic_Computer-main

module load mpi/openmpi-x86_64

export OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=0
unset THERMO_CUDA_DEVICE

# 如果是新的 SSH 会话，需要先 source 环境脚本
: "${BIN:?Please set BIN first}"
: "${WEIGHTS_LIST:?Please set K1,K2,K3 and WEIGHTS_LIST first}"
: "${TEST_IMAGES:?TEST_IMAGES missing}"
: "${TEST_LABELS:?TEST_LABELS missing}"

ROOT="results/physica_a_supplement/nonlinear_control"
mkdir -p "$ROOT"

for J4 in 0.0 1.0; do
  for T in 0.0 0.1; do

    TAG="J4_${J4}_T_${T}"
    DEST="$ROOT/$TAG"

    echo "================================="
    echo "RUN: $TAG"
    echo "================================="

    mkdir -p "$DEST"

    mpirun -np 1 \
      --mca pml ob1 \
      --mca btl self,vader,tcp \
      --mca mtl ^ofi \
      "$BIN" \
      --backend cuda \
      --mode mnist-extract-response-spectrum \
      --out-dir "$DEST" \
      --mnist-images "$TEST_IMAGES" \
      --mnist-labels "$TEST_LABELS" \
      --max-images 100 \
      --num-neurons 256 \
      --input-dim 784 \
      --output-dim 10 \
      --M 512 \
      --dt 0.001 \
      --tf 1.0 \
      --J2 1.0 \
      --mu 1.0 \
      --seed 20261019 \
      --threads 8 \
      --weights-list "$WEIGHTS_LIST" \
      --conditions "kBT=${T},tf=1.0,J4=${J4}" \
      2>&1 | tee "$ROOT/${TAG}.log"

  done
done

echo "P1-B physical extraction completed."
