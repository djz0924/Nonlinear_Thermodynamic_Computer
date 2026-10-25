#!/usr/bin/env bash
set -euo pipefail

# Stage-1 CUDA search for stronger settings. This is designed to find candidates above the CPU N=192 baseline,
# not to guarantee 99%. Use MAX_TRAIN=10000 first for screening, then rerun winners with 60000.

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
MPI_NP=${MPI_NP:-1}
MCA="--mca pml ob1 --mca btl self,vader,tcp"
BIN=${BIN:-./build_cuda/thermo_cpp}
DATA=${DATA:-data/mnist}
MAX_TRAIN=${MAX_TRAIN:-10000}
MAX_TEST=${MAX_TEST:-2000}
EPOCHS=${EPOCHS:-150}

for N in 256 384 512; do
  for SK in 1.2 1.6 2.0; do
    for KBT in 0.1 0.05; do
      TAG="N${N}_sK${SK/./}_kBT${KBT/./}_sW01_train${MAX_TRAIN}"
      FEAT="outputs_features_v4_gpu_${TAG}"
      READ="outputs_readout_v4_gpu_${TAG}"
      EVAL="outputs_eval_v4_gpu_${TAG}_M128_test${MAX_TEST}"
      echo "=== GPU sweep ${TAG} ==="
      mpirun -np ${MPI_NP} ${MCA} ${BIN} \
        --mode mnist-extract-features --backend cuda \
        --out-dir ${FEAT} \
        --mnist-images ${DATA}/train-images-idx3-ubyte \
        --mnist-labels ${DATA}/train-labels-idx1-ubyte \
        --max-images ${MAX_TRAIN} \
        --num-neurons ${N} --input-dim 784 --output-dim 10 \
        --M 64 --tf 1.0 --kBT ${KBT} --sK ${SK} --sW 0.1 --threads ${OMP_NUM_THREADS} \
        --weights-out ${FEAT}/thermo_weights.bin

      mpirun -np 1 ${MCA} ${BIN} \
        --mode mnist-train-readout \
        --out-dir ${READ} \
        --features-in ${FEAT}/features.csv \
        --readout-out ${READ}/readout_weights.csv \
        --epochs ${EPOCHS} --batch-size 128 --lr 0.05 --l2 1e-4 --output-dim 10

      mpirun -np ${MPI_NP} ${MCA} ${BIN} \
        --mode mnist-eval-readout --backend cuda \
        --out-dir ${EVAL} \
        --mnist-images ${DATA}/t10k-images-idx3-ubyte \
        --mnist-labels ${DATA}/t10k-labels-idx1-ubyte \
        --max-images ${MAX_TEST} \
        --num-neurons ${N} --input-dim 784 --output-dim 10 \
        --M 128 --tf 1.0 --kBT ${KBT} --threads ${OMP_NUM_THREADS} \
        --weights-in ${FEAT}/thermo_weights.bin \
        --readout-in ${READ}/readout_weights.csv
    done
  done
done

python3 scripts/summarize_runs.py outputs_eval_v4_gpu_*/mnist_eval_readout_summary.csv || true
