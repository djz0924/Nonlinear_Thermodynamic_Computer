#!/usr/bin/env bash
set -euo pipefail

MPI_ARGS="--mca pml ob1 --mca btl self,vader,tcp"
BIN="./build_cuda/thermo_cpp"

EPOCHS=150
BATCH=128
LR=0.05
L2=1e-3
OUTDIM=10

for CFG in m1 m1_m2 m1_m2_m4
do
  echo "===== Formal moment ablation: ${CFG} ====="

  rm -rf "repro_readout_moment_${CFG}_l2f1e3" "repro_eval_moment_${CFG}_full"

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-train-readout \
    --out-dir "repro_readout_moment_${CFG}_l2f1e3" \
    --features-in "outputs_moment_ablation_DMR_decorK_full/${CFG}/train60000/features.csv" \
    --readout-out "repro_readout_moment_${CFG}_l2f1e3/readout_weights.csv" \
    --epochs ${EPOCHS} \
    --batch-size ${BATCH} \
    --lr ${LR} \
    --l2 ${L2} \
    --output-dim ${OUTDIM}

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-eval-feature-file \
    --out-dir "repro_eval_moment_${CFG}_full" \
    --features-in "outputs_moment_ablation_DMR_decorK_full/${CFG}/full/features.csv" \
    --readout-in "repro_readout_moment_${CFG}_l2f1e3/readout_weights.csv" \
    --output-dim ${OUTDIM}
done

echo "===== Expected results ====="
echo "m1       : 9377/10000 = 93.77%"
echo "m1+m2    : 9682/10000 = 96.82%"
echo "m1+m2+m4 : 9695/10000 = 96.95%"
