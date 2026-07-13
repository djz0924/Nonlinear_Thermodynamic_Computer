#!/usr/bin/env bash
set -euo pipefail

MPI_ARGS="--mca pml ob1 --mca btl self,vader,tcp"
BIN="./build_cuda/thermo_cpp"

EPOCHS=150
BATCH=128
LR=0.05
L2=1e-3
OUTDIM=10

echo "===== Reproduce individual reservoirs ====="
for K in K1 K2 K3
do
  rm -rf "repro_readout_${K}_l2f1e3" "repro_eval_${K}_full"

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-train-readout \
    --out-dir "repro_readout_${K}_l2f1e3" \
    --features-in "outputs_individual_reservoir_blocks_decorK/train60000/${K}/features.csv" \
    --readout-out "repro_readout_${K}_l2f1e3/readout_weights.csv" \
    --epochs ${EPOCHS} \
    --batch-size ${BATCH} \
    --lr ${LR} \
    --l2 ${L2} \
    --output-dim ${OUTDIM}

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-eval-feature-file \
    --out-dir "repro_eval_${K}_full" \
    --features-in "outputs_individual_reservoir_blocks_decorK/full/${K}/features.csv" \
    --readout-in "repro_readout_${K}_l2f1e3/readout_weights.csv" \
    --output-dim ${OUTDIM}
done

echo "===== Reproduce pair reservoirs ====="
for P in K1K2 K1K3 K2K3
do
  rm -rf "repro_readout_pair_${P}_l2f1e3" "repro_eval_pair_${P}_full"

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-train-readout \
    --out-dir "repro_readout_pair_${P}_l2f1e3" \
    --features-in "outputs_pair_reservoir_blocks_decorK/train60000/${P}/features.csv" \
    --readout-out "repro_readout_pair_${P}_l2f1e3/readout_weights.csv" \
    --epochs ${EPOCHS} \
    --batch-size ${BATCH} \
    --lr ${LR} \
    --l2 ${L2} \
    --output-dim ${OUTDIM}

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-eval-feature-file \
    --out-dir "repro_eval_pair_${P}_full" \
    --features-in "outputs_pair_reservoir_blocks_decorK/full/${P}/features.csv" \
    --readout-in "repro_readout_pair_${P}_l2f1e3/readout_weights.csv" \
    --output-dim ${OUTDIM}
done

echo "===== Reproduce DMR-TRS-FL full model ====="
rm -rf repro_readout_DMR_K1K2K3_l2f1e3 repro_eval_DMR_K1K2K3_full

mpirun -np 1 ${MPI_ARGS} ${BIN} \
  --mode mnist-train-readout \
  --out-dir repro_readout_DMR_K1K2K3_l2f1e3 \
  --features-in outputs_features_response_spectrum_decorK_K1K2K3_C1_train60000_M128_4gpu/features.csv \
  --readout-out repro_readout_DMR_K1K2K3_l2f1e3/readout_weights.csv \
  --epochs ${EPOCHS} \
  --batch-size ${BATCH} \
  --lr ${LR} \
  --l2 ${L2} \
  --output-dim ${OUTDIM}

mpirun -np 1 ${MPI_ARGS} ${BIN} \
  --mode mnist-eval-feature-file \
  --out-dir repro_eval_DMR_K1K2K3_full \
  --features-in outputs_features_response_spectrum_decorK_K1K2K3_C1_full_M128_4gpu/features.csv \
  --readout-in repro_readout_DMR_K1K2K3_l2f1e3/readout_weights.csv \
  --output-dim ${OUTDIM}

echo "===== Expected DMR result: 9695/10000 = 96.95% ====="
