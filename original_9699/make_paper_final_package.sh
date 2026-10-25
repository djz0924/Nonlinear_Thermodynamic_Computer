#!/usr/bin/env bash
set -euo pipefail

FINAL="paper_final_v10_3_full_test"

echo "============================================================"
echo "Create paper-final full-test-only reproducibility package"
echo "Target: ${FINAL}"
echo "============================================================"

rm -rf "${FINAL}"

mkdir -p "${FINAL}"/{features,readouts,eval,results,scripts,configs,weights,manifests,reproduced}
mkdir -p "${FINAL}/features"/{dmr,individual,pair,moment_ablation}
mkdir -p "${FINAL}/readouts"/{dmr,individual,pair,moment_ablation}
mkdir -p "${FINAL}/eval"/{dmr,individual,pair,moment_ablation,logits_fusion,error_overlap}

echo
echo "===== Copy DMR full model features/readout/eval ====="

cp -a outputs_features_response_spectrum_decorK_K1K2K3_C1_train60000_M128_4gpu/features.csv \
  "${FINAL}/features/dmr/train60000_K1K2K3_features.csv"

cp -a outputs_features_response_spectrum_decorK_K1K2K3_C1_full_M128_4gpu/features.csv \
  "${FINAL}/features/dmr/full_K1K2K3_features.csv"

cp -a outputs_readout_response_spectrum_decorK_K1K2K3_C1_l2f1e3/readout_weights.csv \
  "${FINAL}/readouts/dmr/readout_K1K2K3_l2f1e3.csv"

cp -a outputs_eval_response_spectrum_decorK_K1K2K3_C1_l2f1e3_full \
  "${FINAL}/eval/dmr/eval_K1K2K3_full"

echo
echo "===== Copy individual reservoir data ====="

for K in K1 K2 K3
do
  cp -a "outputs_individual_reservoir_blocks_decorK/train60000/${K}/features.csv" \
    "${FINAL}/features/individual/train60000_${K}_features.csv"

  cp -a "outputs_individual_reservoir_blocks_decorK/full/${K}/features.csv" \
    "${FINAL}/features/individual/full_${K}_features.csv"

  cp -a "outputs_readout_individual_${K}_l2f1e3/readout_weights.csv" \
    "${FINAL}/readouts/individual/readout_${K}/features.csv" \
    "${FINAL}/features/individual/full_${K}_features.csv"

  cp -a "outputs_readout_individual_${KK}_l2f1e3.csv"

  cp -a "outputs_eval_individual_${K}_l2f1e3_full" \
    "${FINAL}/eval/individual/eval_${K}_full"
done

echo
echo "===== Copy pair reservoir data ====="

for P in K1K2 K1K3 K2K3
do
  cp -a "outputs_pair_reservoir_blocks_decorK/train60000/${P}/features.csv" \
    "${FINAL}/features/pair/train60000_${P}_features.csv"

  cp -a "outputs_pair_reservoir_blocks_decorK/full/${P}/features.csv" \
    "${FINAL}/features/pair/full_${P}_features.csv"

  cp -a "outputs_readout_pair_${P}_l2f1e3/readout_weights.csv" \
    "${FINAL}/readouts/pair/readout_${P}_l2f1e3.csv"

  cp -a "outputs_eval_pair_${P}_l2f1e3_full" \
    "${FINAL}/eval/pair/eval_${P}_full"
done

echo
echo "===== Copy moment-order ablation data ====="

for CFG in m1 m1_m2 m1_m2_m4
do
  cp -a "outputs_moment_ablation_DMR_decorK_full/${CFG}/train60000/features.csv" \
    "${FINAL}/features/moment_ablation/train60000_${CFG}_features.csv"

  cp -a "outputs_moment_ablation_DMR_decorK_full/${CFG}/full/features.csv" \
    "${FINAL}/features/moment_ablation/full_${CFG}_features.csv"

  cp -a "outputs_readout_moment_ablation_DMR_decorK_${CFG}_l2f1e3/readout_weights.csv" \
    "${FINAL}/readouts/moment_ablation/readout_${CFG}_l2f1e3.csv"

  cp -a "outputs_eval_moment_ablation_DMR_decorK_${CFG}_l2f1e3_full" \
    "${FINAL}/eval/moment_ablation/eval_${CFG}_full"
done

echo
echo "===== Copy logits fusion and error-overlap outputs ====="

cp -a outputs_logits_ensemble_decorK_equal_full \
  "${FINAL}/eval/logits_fusion/equal_full"

cp -a outputs_logits_ensemble_decorK_weighted_full \
  "${FINAL}/eval/logits_fusion/weighted_full"

cp -a outputs_error_overlap_decorK_full \
  "${FINAL}/eval/error_overlap/full"

echo
echo "===== Copy trained K weights if available ====="

if [ -f baselines/current_best/thermo_weights_energy_trainable_k.bin ]; then
  cp -a baselines/current_best/thermo_weights_energy_trainable_k.bin \
    "${FINAL}/weights/K1_v9_best_energyK.bin"
fi

if [ -f outputs_train_k_energy_general_K2_from_v5K_klr001_ep60/thermo_weights_energy_trainable_k.bin ]; then
  cp -a outputs_train_k_energy_general_K2_from_v5K_klr001_ep60/thermo_weights_energy_trainable_k.bin \
    "${FINAL}/weights/K2_from_v5K_energyK.bin"
fi

if [ -f outputs_train_k_energy_general_K3_random_klr001_ep80/thermo_weights_energy_trainable_k.bin ]; then
  cp -a outputs_train_k_energy_general_K3_random_klr001_ep80/thermo_weights_energy_trainable_k.bin \
    "${FINAL}/weights/K3_random_sW02_energyK.bin"
fi

echo
echo "===== Write result CSV files ====="

cat > "${FINAL}/results/main_ablation_full.csv" <<'EOF'
category,model,feature_dim,test_correct,test_total,test_accuracy
single,K1,768,9651,10000,0.9651
single,K2,768,9682,10000,0.9682
single,K3,768,9603,10000,0.9603
pair,K1K2,1536,9658,10000,0.9658
pair,K1K3,1536,9683,10000,0.9683
pair,K2K3,1536,9680,10000,0.9680
dmr,K1K2K3,2304,9695,10000,0.9695
EOF

cat > "${FINAL}/results/fusion_comparison_full.csv" <<'EOF'
method,feature_or_readout_space,fusion_rule,test_correct,test_total,test_accuracy
Best SR-TRS,768,K2 only,9682,10000,0.9682
DMR-TRS-LF equal,3x10 logits,(z1+z2+z3)/3,9684,10000,0.9684
DMR-TRS-FL proposed,2304 features,[phi_K1,phi_K2,phi_K3],9695,10000,0.9695
EOF

cat > "${FINAL}/results/moment_order_ablation_full.csv" <<'EOF'
feature_channels,feature_dim,test_correct,test_total,test_accuracy
m1,768,9377,10000,0.9377
m1_m2,1536,9682,10000,0.9682
m1_m2_m4,2304,9695,10000,0.9695
EOF

cat > "${FINAL}/results/wrong_set_overlap_full.csv" <<'EOF'
model_pair,EA,EB,intersection,union,jaccard
K1_vs_K2,349,318,275,392,0.7015
K1_vs_K3,349,397,275,471,0.5839
K2_vs_K3,318,397,250,465,0.5376
K1_vs_K1K2K3,349,305,258,396,0.6515
K2_vs_K1K2K3,318,305,250,373,0.6702
K3_vs_K1K2K3,397,305,254,448,0.5670
EOF

echo
echo "===== Write reproduction scripts ====="

cat > "${FINAL}/scripts/reproduce_main_full.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PAPER="${ROOT}/paper_final_v10_3_full_test"

cd "${ROOT}"

MPI_ARGS="--mca pml ob1 --mca btl self,vader,tcp"
BIN="./build_cuda/thermo_cpp"

EPOCHS=150
BATCH=128
LR=0.05
L2=1e-3
OUTDIM=10

mkdir -p "${PAPER}/reproduced"

echo "===== Reproduce individual reservoirs ====="

for K in K1 K2 K3
do
  rm -rf "${PAPER}/reproduced/readout_${K}_l2f1e3" "${PAPER}/reproduced/eval_${K}_full"

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-train-readout \
    --out-dir "${PAPER}/reproduced/readout_${K}_l2f1e3" \
    --features-in "${PAPER}/features/individual/train60000_${K}_features.csv" \
    --readout-out "${PAPER}/reproduced/readout_${K}_l2f1e3/readout_weights.csv" \
    --epochs ${EPOCHS} \
    --batch-size ${BATCH} \
    --lr ${LR} \
    --l2 ${L2} \
    --output-dim ${OUTDIM}

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-eval-feature-file \
    --out-dir "${PAPER}/reproduced/eval_${K}_full" \
    --features-in "${PAPER}/features/individual/full_${K}_features.csv" \
    --readout-in "${PAPER}/reproduced/readout_${K}_l2f1e3/readout_weights.csv" \
    --output-dim ${OUTDIM}
done

echo "===== Reproduce pair reservoirs ====="

for P in K1K2 K1K3 K2K3
do
  rm -rf "${PAPER}/reproduced/readout_pair_${P}_l2f1e3" "${PAPER}/reproduced/eval_pair_${P}_full"

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-train-readout \
    --out-dir "${PAPER}/reproduced/readout_pair_${P}_l2f1e3" \
    --features-in "${PAPER}/features/pair/train60000_${P}_features.csv" \
    --readout-out "${PAPER}/reproduced/readout_pair_${P}_l2f1e3/readout_weights.csv" \
    --epochs ${EPOCHS} \
    --batch-size ${BATCH} \
    --lr ${LR} \
    --l2 ${L2} \
    --output-dim ${OUTDIM}

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-eval-feature-file \
    --out-dir "${PAPER}/reproduced/eval_pair_${P}_full" \
    --features-in "${PAPER}/features/pair/full_${P}_features.csv" \
    --readout-in "${PAPER}/reproduced/readout_pair_${P}_l2f1e3/readout_weights.csv" \
    --output-dim ${OUTDIM}
done

echo "===== Reproduce DMR-TRS-FL full model ====="

rm -rf "${PAPER}/reproduced/readout_DMR_K1K2K3_l2f1e3" "${PAPER}/reproduced/eval_DMR_K1K2K3_full"

mpirun -np 1 ${MPI_ARGS} ${BIN} \
  --mode mnist-train-readout \
  --out-dir "${PAPER}/reproduced/readout_DMR_K1K2K3_l2f1e3" \
  --features-in "${PAPER}/features/dmr/train60000_K1K2K3_features.csv" \
  --readout-out "${PAPER}/reproduced/readout_DMR_K1K2K3_l2f1e3/readout_weights.csv" \
  --epochs ${EPOCHS} \
  --batch-size ${BATCH} \
  --lr ${LR} \
  --l2 ${L2} \
  --output-dim ${OUTDIM}

mpirun -np 1 ${MPI_ARGS} ${BIN} \
  --mode mnist-eval-feature-file \
  --out-dir "${PAPER}/reproduced/eval_DMR_K1K2K3_full" \
  --features-in "${PAPER}/features/dmr/full_K1K2K3_features.csv" \
  --readout-in "${PAPER}/reproduced/readout_DMR_K1K2K3_l2f1e3/readout_weights.csv" \
  --output-dim ${OUTDIM}

echo "Expected DMR-TRS-FL: 9695/10000 = 96.95%"
EOF

cat > "${FINAL}/scripts/reproduce_moment_ablation_full.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PAPER="${ROOT}/paper_final_v10_3_full_test"

cd "${ROOT}"

MPI_ARGS="--mca pml ob1 --mca btl self,vader,tcp"
BIN="./build_cuda/thermo_cpp"

EPOCHS=150
BATCH=128
LR=0.05
L2=1e-3
OUTDIM=10

mkdir -p "${PAPER}/reproduced"

for CFG in m1 m1_m2 m1_m2_m4
do
  echo "===== Formal moment ablation: ${CFG} ====="

  rm -rf "${PAPER}/reproduced/readout_moment_${CFG}_l2f1e3" "${PAPER}/reproduced/eval_moment_${CFG}_full"

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-train-readout \
    --out-dir "${PAPER}/reproduced/readout_moment_${CFG}_l2f1e3" \
    --features-in "${PAPER}/features/moment_ablation/train60000_${CFG}_features.csv" \
    --readout-out "${PAPER}/reproduced/readout_moment_${CFG}_l2f1e3/readout_weights.csv" \
    --epochs ${EPOCHS} \
    --batch-size ${BATCH} \
    --lr ${LR} \
    --l2 ${L2} \
    --output-dim ${OUTDIM}

  mpirun -np 1 ${MPI_ARGS} ${BIN} \
    --mode mnist-eval-feature-file \
    --out-dir "${PAPER}/reproduced/eval_moment_${CFG}_full" \
    --features-in "${PAPER}/features/moment_ablation/full_${CFG}_features.csv" \
    --readout-in "${PAPER}/reproduced/readout_moment_${CFG}_l2f1e3/readout_weights.csv" \
    --output-dim ${OUTDIM}
done

echo "Expected:"
echo "m1       : 9377/10000 = 93.77%"
echo "m1+m2    : 9682/10000 = 96.82%"
echo "m1+m2+m4 : 9695/10000 = 96.95%"
EOF

cat > "${FINAL}/scripts/reproduce_logits_fusion_full.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PAPER="${ROOT}/paper_final_v10_3_full_test"

cd "${ROOT}"

mkdir -p "${PAPER}/reproduced"

rm -rf "${PAPER}/reproduced/logits_equal_full"

python scripts/logits_ensemble_eval.py \
  --out "${PAPER}/reproduced/logits_equal_full" \
  --output-dim 10 \
  --model K1 \
    "${PAPER}/features/individual/full_K1_features.csv" \
    "${PAPER}/readouts/individual/readout_K1_l2f1e3.csv" \
  --model K2 \
    "${PAPER}/features/individual/full_K2_features.csv" \
    "${PAPER}/readouts/individual/readout_K2_l2f1e3.csv" \
  --model K3 \
    "${PAPER}/features/individual/full_K3_features.csv" \
    "${PAPER}/readouts/individual/readout_K3_l2f1e3.csv" \
  --weights K1=0.3333333333,K2=0.3333333333,K3=0.3333333333

cat "${PAPER}/reproduced/logits_equal_full/logits_ensemble_summary.csv"

echo "Expected DMR-TRS-LF equal: 9684/10000 = 96.84%"
EOF

chmod +x "${FINAL}/scripts/"*.sh

echo
echo "===== Write README ====="

cat > "${FINAL}/README.md" <<'EOF'
# Paper-final full-test reproducibility package

This directory contains the paper-final reproducibility package for:

**Thermodynamic Response Spectroscopy in Decorrelated Multi-Reservoir Nonequilibrium Computing**

This package is full-test-only. Earlier `test2000` diagnostic outputs are not part of the official paper result path.

## Main full-test results

| Model | Feature dim. | Full-test correct | Accuracy |
|---|---:|---:|---:|
| SR-TRS K1 | 768 | 9651 / 10000 | 96.51% |
| SR-TRS K2 | 768 | 9682 / 10000 | 96.82% |
| SR-TRS K3 | 768 | 9603 / 10000 | 96.03% |
| PR-TRS K1K2 | 1536 | 9658 / 10000 | 96.58% |
| PR-TRS K1K3 | 1536 | 9683 / 10000 | 96.83% |
| PR-TRS K2K3 | 1536 | 9680 / 10000 | 96.80% |
| DMR-TRS-FL K1K2K3 | 2304 | 9695 / 10000 | 96.95% |

## Fusion comparison

| Method | Space | Full-test correct | Accuracy |
|---|---:|---:|---:|
| Best SR-TRS K2 | 768 | 9682 / 10000 | 96.82% |
| Equal logits late fusion | 3x10 logits | 9684 / 10000 | 96.84% |
| Feature-level fusion | 2304 features | 9695 / 10000 | 96.95% |

## Moment-order ablation

| Feature channels | Feature dim. | Full-test correct | Accuracy |
|---|---:|---:|---:|
| m1 | 768 | 9377 / 10000 | 93.77% |
| m1,m2 | 1536 | 9682 / 10000 | 96.82% |
| m1,m2,m4 | 2304 | 9695 / 10000 | 96.95% |

## Build

From the repository root:

```bash
mkdir -p build_cuda
cd build_cuda
cmake ..
make -j
cd ..
