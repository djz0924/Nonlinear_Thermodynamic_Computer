#!/usr/bin/env bash
set -euo pipefail

# Full-paper MNIST reproduction scans:
#   train: official 60,000 MNIST training images
#   test : official 10,000 MNIST test images
#   reservoirs: K1/K2/K3 rebuilt on all 60,000 training images
#   fixed readout: epochs=150, batch=128, lr=0.05, l2=1e-3, seed=20260621
#
# Usage from repository root:
#   bash scripts/run_mnist_paper_60k10k_scans.sh build-reservoirs
#   bash scripts/run_mnist_paper_60k10k_scans.sh tf
#   bash scripts/run_mnist_paper_60k10k_scans.sh kbt
#   bash scripts/run_mnist_paper_60k10k_scans.sh all
#   bash scripts/run_mnist_paper_60k10k_scans.sh summarize
#
# Resume behavior: existing complete features/readout/evaluation files are reused.
# Set FORCE=1 to delete and recompute a coordinate or reservoir stage.

ACTION=${1:-all}
ROOT=$(pwd)

SDE_BIN=${SDE_BIN:-./build_cuda_v2/thermo_paper_v2}
LEGACY_BIN=${LEGACY_BIN:-./build_legacy_nompi/thermo_cpp}
PYTHON=${PYTHON:-python}
NP=${NP:-4}
OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
FORCE=${FORCE:-0}

TRAIN_IMAGES=${TRAIN_IMAGES:-data/mnist/train-images-idx3-ubyte}
TRAIN_LABELS=${TRAIN_LABELS:-data/mnist/train-labels-idx1-ubyte}
TEST_IMAGES=${TEST_IMAGES:-data/mnist/t10k-images-idx3-ubyte}
TEST_LABELS=${TEST_LABELS:-data/mnist/t10k-labels-idx1-ubyte}

WEIGHT_DIR=${WEIGHT_DIR:-artifacts/weights_60k}
TRAINING_ROOT=${TRAINING_ROOT:-paper_60k10k/reservoir_training}
SCAN_ROOT=${SCAN_ROOT:-paper_60k10k/scans}
LOG_ROOT=${LOG_ROOT:-logs/paper_60k10k_scans}

N=256
D=784
C=10
M=128
J2=1.0
J4=1.0
MU=1.0
DT=0.001
X0=0.0
BOUNDARY=hard-clip
CLIP_X=4.0
TRAJECTORY_SEED=20260609
READOUT_SEED=20260621
READOUT_EPOCHS=150
READOUT_BATCH=128
READOUT_LR=0.05
READOUT_L2=0.001
THREADS=${OMP_NUM_THREADS}

TF_VALUES=(0.01 0.02 0.05 0.1 0.2 0.5 1.0 2.0 4.0)
KBT_VALUES=(0 0.025 0.05 0.1 0.2 0.4)

export CUDA_VISIBLE_DEVICES
export OMP_NUM_THREADS
export OMP_PROC_BIND=${OMP_PROC_BIND:-spread}
export OMP_PLACES=${OMP_PLACES:-cores}
export OMPI_MCA_pml=${OMPI_MCA_pml:-ob1}
export OMPI_MCA_btl=${OMPI_MCA_btl:-self,vader,tcp}
export OMPI_MCA_mtl=${OMPI_MCA_mtl:-^ofi}
unset THERMO_CUDA_DEVICE || true

MPI=(mpirun -np "$NP" --mca pml ob1 --mca btl self,vader,tcp)

mkdir -p "$WEIGHT_DIR" "$TRAINING_ROOT" "$SCAN_ROOT" "$LOG_ROOT"

require_file() {
  [[ -s "$1" ]] || { echo "ERROR: missing file: $1" >&2; exit 2; }
}

for file in "$SDE_BIN" "$LEGACY_BIN" "$TRAIN_IMAGES" "$TRAIN_LABELS" "$TEST_IMAGES" "$TEST_LABELS"; do
  require_file "$file"
done

run_logged() {
  local logfile=$1
  shift
  echo "+ $*" | tee -a "$logfile"
  "$@" 2>&1 | tee -a "$logfile"
}

safe_tag() {
  local value=$1
  value=${value//./p}
  value=${value//-/m}
  printf '%s' "$value"
}

build_reservoirs() {
  local K1="$WEIGHT_DIR/K1_60k.bin"
  local K2="$WEIGHT_DIR/K2_60k.bin"
  local K3="$WEIGHT_DIR/K3_60k.bin"
  local K2_MEAN="$TRAINING_ROOT/K2_mean/K2_mean_60k.bin"
  local log="$LOG_ROOT/00_build_reservoirs_60k.log"

  if [[ "$FORCE" == "1" ]]; then
    rm -rf "$TRAINING_ROOT"
    rm -f "$K1" "$K2" "$K3"
    mkdir -p "$TRAINING_ROOT"
  fi

  if [[ ! -s "$K1" ]]; then
    mkdir -p "$TRAINING_ROOT/K1"
    run_logged "$log" "$LEGACY_BIN" \
      --mode mnist-train-k-readout-energy \
      --out-dir "$TRAINING_ROOT/K1" \
      --mnist-images "$TRAIN_IMAGES" \
      --mnist-labels "$TRAIN_LABELS" \
      --max-images 60000 \
      --num-neurons "$N" --input-dim "$D" --output-dim "$C" \
      --J2 "$J2" --J4 "$J4" --mu "$MU" --kBT 0.1 --dt "$DT" --tf 1.0 \
      --boundary "$BOUNDARY" --clip-x "$CLIP_X" \
      --threads "$THREADS" --seed 20260611 \
      --sW 0.1 --sK 1.2 --sB 0.02 --sF 0.1 \
      --weights-out "$K1" \
      --readout-out "$TRAINING_ROOT/K1/surrogate_readout.csv" \
      --epochs 60 --batch-size 128 --k-lr 0.001 --f-lr 0.05 \
      --l2-k 1e-5 --l2-f 1e-3
  else
    echo "SKIP: $K1 already exists"
  fi

  if [[ ! -s "$K2_MEAN" ]]; then
    mkdir -p "$TRAINING_ROOT/K2_mean"
    run_logged "$log" "$LEGACY_BIN" \
      --mode mnist-train-k-readout \
      --out-dir "$TRAINING_ROOT/K2_mean" \
      --mnist-images "$TRAIN_IMAGES" \
      --mnist-labels "$TRAIN_LABELS" \
      --max-images 60000 \
      --num-neurons "$N" --input-dim "$D" --output-dim "$C" \
      --J2 "$J2" --J4 "$J4" --mu "$MU" --kBT 0.1 --dt "$DT" --tf 1.0 \
      --boundary "$BOUNDARY" --clip-x "$CLIP_X" \
      --threads "$THREADS" --seed 20260612 \
      --sW 0.1 --sK 1.2 --sB 0.02 --sF 0.1 \
      --weights-out "$K2_MEAN" \
      --readout-out "$TRAINING_ROOT/K2_mean/surrogate_readout.csv" \
      --epochs 100 --batch-size 128 --k-lr 0.003 --f-lr 0.05 \
      --l2-k 1e-5 --l2-f 1e-3
  else
    echo "SKIP: $K2_MEAN already exists"
  fi

  if [[ ! -s "$K2" ]]; then
    mkdir -p "$TRAINING_ROOT/K2_energy"
    run_logged "$log" "$LEGACY_BIN" \
      --mode mnist-train-k-readout-energy \
      --out-dir "$TRAINING_ROOT/K2_energy" \
      --mnist-images "$TRAIN_IMAGES" \
      --mnist-labels "$TRAIN_LABELS" \
      --max-images 60000 \
      --num-neurons "$N" --input-dim "$D" --output-dim "$C" \
      --J2 "$J2" --J4 "$J4" --mu "$MU" --kBT 0.1 --dt "$DT" --tf 1.0 \
      --boundary "$BOUNDARY" --clip-x "$CLIP_X" \
      --threads "$THREADS" --seed 20260612 \
      --sW 0.1 --sK 1.2 --sB 0.02 --sF 0.1 \
      --weights-in "$K2_MEAN" \
      --weights-out "$K2" \
      --readout-out "$TRAINING_ROOT/K2_energy/surrogate_readout.csv" \
      --epochs 60 --batch-size 128 --k-lr 0.001 --f-lr 0.05 \
      --l2-k 1e-5 --l2-f 1e-3
  else
    echo "SKIP: $K2 already exists"
  fi

  if [[ ! -s "$K3" ]]; then
    mkdir -p "$TRAINING_ROOT/K3"
    run_logged "$log" "$LEGACY_BIN" \
      --mode mnist-train-k-readout-energy \
      --out-dir "$TRAINING_ROOT/K3" \
      --mnist-images "$TRAIN_IMAGES" \
      --mnist-labels "$TRAIN_LABELS" \
      --max-images 60000 \
      --num-neurons "$N" --input-dim "$D" --output-dim "$C" \
      --J2 "$J2" --J4 "$J4" --mu "$MU" --kBT 0.1 --dt "$DT" --tf 1.0 \
      --boundary "$BOUNDARY" --clip-x "$CLIP_X" \
      --threads "$THREADS" --seed 20260613 \
      --sW 0.2 --sK 1.2 --sB 0.02 --sF 0.1 \
      --weights-out "$K3" \
      --readout-out "$TRAINING_ROOT/K3/surrogate_readout.csv" \
      --epochs 80 --batch-size 128 --k-lr 0.001 --f-lr 0.05 \
      --l2-k 1e-5 --l2-f 1e-3
  else
    echo "SKIP: $K3 already exists"
  fi

  require_file "$K1"; require_file "$K2"; require_file "$K3"

  "$PYTHON" scripts/inspect_reservoir_weights.py \
    --model K1 "$K1" --model K2 "$K2" --model K3 "$K3" \
    --out "$WEIGHT_DIR/weights_metadata_60k.json" | tee "$LOG_ROOT/00_weights_metadata_60k.log"

  sha256sum "$K1" "$K2" "$K3" > "$WEIGHT_DIR/SHA256SUMS_60k.txt"
  echo "Reservoir construction on all 60,000 MNIST training images completed."
}

weights_list() {
  printf '%s,%s,%s' "$WEIGHT_DIR/K1_60k.bin" "$WEIGHT_DIR/K2_60k.bin" "$WEIGHT_DIR/K3_60k.bin"
}

write_condition_json() {
  local dir=$1 kbt=$2 tf=$3
  "$PYTHON" - "$dir/condition.json" "$kbt" "$tf" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps({"kBT": float(sys.argv[2]), "tf": float(sys.argv[3])}, indent=2) + "\n")
PY
}

run_condition() {
  local kbt=$1
  local tf=$2
  local ktag ttag tag base log train_dir test_dir readout_dir eval_dir
  ktag=$(safe_tag "$kbt")
  ttag=$(safe_tag "$tf")
  tag="kBT_${ktag}_tf_${ttag}"
  base="$SCAN_ROOT/conditions/$tag"
  log="$LOG_ROOT/${tag}.log"
  train_dir="$base/features_train60000"
  test_dir="$base/features_test10000"
  readout_dir="$base/readout"
  eval_dir="$base/eval_test10000"

  if [[ "$FORCE" == "1" ]]; then
    rm -rf "$base"
  fi
  mkdir -p "$base"
  write_condition_json "$base" "$kbt" "$tf"

  local weights
  weights=$(weights_list)

  if [[ ! -s "$train_dir/features.csv" || ! -s "$train_dir/paper_v2_extract_summary.json" ]]; then
    rm -rf "$train_dir"
    run_logged "$log" "${MPI[@]}" "$SDE_BIN" \
      --mode extract-mnist --backend cuda \
      --out-dir "$train_dir" \
      --mnist-images "$TRAIN_IMAGES" --mnist-labels "$TRAIN_LABELS" \
      --max-samples 60000 \
      --weights-list "$weights" \
      --conditions "kBT=$kbt,tf=$tf,J2=$J2,J4=$J4" \
      --moment-basis raw124 --M "$M" \
      --num-neurons "$N" --input-dim "$D" --output-dim "$C" \
      --J2 "$J2" --J4 "$J4" --mu "$MU" --kBT "$kbt" --dt "$DT" --tf "$tf" --x0 "$X0" \
      --boundary "$BOUNDARY" --clip-x "$CLIP_X" \
      --seed "$TRAJECTORY_SEED" --seed-policy independent --threads "$THREADS"
  else
    echo "SKIP: train features $tag"
  fi

  if [[ ! -s "$readout_dir/readout_weights.csv" ]]; then
    rm -rf "$readout_dir"
    mkdir -p "$readout_dir"
    run_logged "$log" "$LEGACY_BIN" \
      --mode mnist-train-readout \
      --out-dir "$readout_dir" \
      --features-in "$train_dir/features.csv" \
      --readout-out "$readout_dir/readout_weights.csv" \
      --epochs "$READOUT_EPOCHS" --batch-size "$READOUT_BATCH" \
      --lr "$READOUT_LR" --l2 "$READOUT_L2" \
      --seed "$READOUT_SEED" --output-dim "$C"
  else
    echo "SKIP: readout $tag"
  fi

  if [[ ! -s "$test_dir/features.csv" || ! -s "$test_dir/paper_v2_extract_summary.json" ]]; then
    rm -rf "$test_dir"
    run_logged "$log" "${MPI[@]}" "$SDE_BIN" \
      --mode extract-mnist --backend cuda \
      --out-dir "$test_dir" \
      --mnist-images "$TEST_IMAGES" --mnist-labels "$TEST_LABELS" \
      --max-samples 10000 \
      --weights-list "$weights" \
      --conditions "kBT=$kbt,tf=$tf,J2=$J2,J4=$J4" \
      --moment-basis raw124 --M "$M" \
      --num-neurons "$N" --input-dim "$D" --output-dim "$C" \
      --J2 "$J2" --J4 "$J4" --mu "$MU" --kBT "$kbt" --dt "$DT" --tf "$tf" --x0 "$X0" \
      --boundary "$BOUNDARY" --clip-x "$CLIP_X" \
      --seed "$TRAJECTORY_SEED" --seed-policy independent --threads "$THREADS"
  else
    echo "SKIP: test features $tag"
  fi

  if [[ ! -s "$eval_dir/feature_file_eval_summary.csv" ]]; then
    rm -rf "$eval_dir"
    run_logged "$log" "$LEGACY_BIN" \
      --mode mnist-eval-feature-file \
      --out-dir "$eval_dir" \
      --features-in "$test_dir/features.csv" \
      --readout-in "$readout_dir/readout_weights.csv" \
      --output-dim "$C"
  else
    echo "SKIP: test evaluation $tag"
  fi

  echo "COMPLETE: $tag"
}

run_tf_scan() {
  build_reservoirs
  for tf in "${TF_VALUES[@]}"; do
    run_condition 0.1 "$tf"
  done
}

run_kbt_scan() {
  build_reservoirs
  for kbt in "${KBT_VALUES[@]}"; do
    run_condition "$kbt" 1.0
  done
}

summarize() {
  require_file scripts/summarize_mnist_paper_scans.py
  "$PYTHON" scripts/summarize_mnist_paper_scans.py --root "$SCAN_ROOT"
}

case "$ACTION" in
  build-reservoirs)
    build_reservoirs
    ;;
  tf)
    run_tf_scan
    summarize
    ;;
  kbt|kBT)
    run_kbt_scan
    summarize
    ;;
  all)
    run_tf_scan
    run_kbt_scan
    summarize
    ;;
  summarize)
    summarize
    ;;
  *)
    echo "Usage: $0 {build-reservoirs|tf|kbt|all|summarize}" >&2
    exit 2
    ;;
esac
