# Paper-v2 locked reproducibility update

This package adds a clean development/validation/test protocol and a unified
finite-time moment extractor for the manuscript.  It is designed to be copied
over the repository root.

The existing `thermo_cpp` executable is retained for weight-surrogate training
and linear-readout training.  The new `thermo_paper_v2` executable is the only
extractor used by the paper-v2 protocol.  Its CPU implementation is invariant
to the OpenMP thread count, and both CPU and CUDA paths accumulate
`E[x]`, `E[x^2]`, `E[x^3]`, and `E[x^4]` from the same trajectory ensemble.
The following bases are then derived without rerunning or changing the samples:

- `raw1`: `E[x]`
- `raw12`: `E[x], E[x^2]`
- `raw124`: `E[x], E[x^2], E[x^4]`
- `central124`: mean, variance, fourth central moment
- `shape`: mean, variance, excess kurtosis

Hard clipping is explicit and every extraction writes clip-event diagnostics.
The coupled recurrent matrix is not assumed to be symmetric; the provided
inspection script reports its symmetry error and spectral radius.

## 1. Install with backups

From the extracted patch directory, install into an existing repository clone:

```bash
python install_paper_v2.py --repo /path/to/Nonlinear_Thermodynamic_Computer
```

The installer backs up every overwritten file under
`.paper_v2_backup/<UTC timestamp>/`, copies the replacement files, and applies
the conservative in-place compatibility patches.  To inspect the operation
without changing files, add `--dry-run`.

For a manual overlay, copy the package contents to the repository root while
preserving directories, then run:

```bash
python apply_existing_patches.py --repo .
```

The small compatibility patch does three things:

1. replaces the hidden always-on network clipping with explicit
   `--boundary none|hard-clip`; passing legacy `--clip-x` still enables clipping;
2. routes the four legacy CPU moment functions through the same unified
   `E[x]`, `E[x^2]`, `E[x^3]`, `E[x^4]` accumulator used by paper-v2;
3. fixes the feature-standard-deviation accumulator so it starts at zero.

The package also replaces `src/thermo_network_cuda.cu` with compatibility
wrappers that route the legacy CUDA feature modes through the unified CUDA
moment implementation.

## 2. Build

```bash
cmake -S . -B build_cuda \
  -DTHERMO_ENABLE_MPI=ON \
  -DTHERMO_ENABLE_CUDA=ON \
  -DTHERMO_BUILD_TESTS=ON \
  -DCMAKE_CXX_COMPILER=mpicxx \
  -DCMAKE_CUDA_COMPILER=nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80

cmake --build build_cuda -j
ctest --test-dir build_cuda --output-on-failure
```

For a CPU-only verification build:

```bash
cmake -S . -B build_cpu \
  -DTHERMO_ENABLE_MPI=ON \
  -DTHERMO_ENABLE_CUDA=OFF \
  -DTHERMO_BUILD_TESTS=ON \
  -DCMAKE_CXX_COMPILER=mpicxx
cmake --build build_cpu -j
ctest --test-dir build_cpu --output-on-failure
```

## 3. Python environment

```bash
conda env create -f environment.yml
conda activate thermo-paper-v2
```

or install only the analysis dependencies:

```bash
python -m pip install -r requirements.txt
```

## 4. Create the immutable development split

```bash
python scripts/make_mnist_splits.py \
  --labels data/mnist/train-labels-idx1-ubyte \
  --train-out splits/mnist_train55k.csv \
  --val-out splits/mnist_val5k.csv \
  --val-size 5000 \
  --seed 20260609

python tests/test_split_disjointness.py
```

The split is stratified and stores original MNIST indices.  Do not replace it
after any validation result has been observed.

## 5. Build K1/K2/K3 with explicit provenance

```bash
bash scripts/build_paper_reservoirs_v2.sh
```

Construction is fixed as follows:

- K1: independent random initialization, `sW=0.1`, energy-polynomial fixed-point surrogate;
- K2: independent mean-response fixed-point surrogate, followed by energy-polynomial refinement;
- K3: independent random initialization, `sW=0.2`, with no `--weights-in` argument.

The script writes `artifacts/weights_metadata.json`, including SHA256,
`||W-W^T||_F/||W||_F`, spectral radius, norms, and dimensions.

The term *surrogate* is intentional: K training uses deterministic local
fixed-point polynomial features.  The surrogate readout is discarded.  Final
features are always re-extracted from finite-time stochastic trajectories.

## 6. Validation-only model selection

Primary model only:

```bash
python scripts/run_locked_protocol.py \
  --config configs/paper_v2_mnist.json \
  --stage validate-primary
```

Complete required ablation matrix:

```bash
python scripts/run_locked_protocol.py \
  --config configs/paper_v2_mnist.json \
  --stage validate-matrix
```

This covers:

- moment bases: raw1, raw12, raw124, central124, shape;
- K1, K2, K3, all pairs, and K1+K2+K3;
- K2×3 independent-noise control;
- K2 with `M=384` trajectory-budget control.

The L2 penalty is selected separately for every feature dimension using only
the 55,000 development samples and 5,000 validation samples.  Learning rate,
training epochs, batch size, and the selection seed are predeclared in the
configuration.  The official test set is not read.  The five-seed stability
suite is run separately after hyperparameter selection.

## 7. Fit validation-only late fusion and lock

Fit temperature scaling, convex logit weights, and the 30-dimensional stacking
readout using only validation logits:

```bash
python scripts/run_locked_protocol.py \
  --config configs/paper_v2_mnist.json \
  --stage fit-fusion
```

Then lock every reservoir/moment/readout/fusion choice:

```bash
python scripts/run_locked_protocol.py \
  --config configs/paper_v2_mnist.json \
  --stage lock
```

Before locking, commit the replacement code, configuration, and generated
split CSV files so that `git status --short` is empty.  Then review
`artifacts/locked_hyperparameters.json`.  It records the Git commit, weight
hashes, configuration hash, environment, selected hyperparameters, and the
primary model.  The lock file is immutable; official-test outcomes are written
only to a separate sentinel.

## 8. Nonequilibrium scans

After locking, run validation-only scans using the locked primary readout
hyperparameters:

```bash
python scripts/run_locked_protocol.py --config configs/paper_v2_mnist.json --stage scan-tf
python scripts/run_locked_protocol.py --config configs/paper_v2_mnist.json --stage scan-kBT
```

The scan extractor uses common random numbers across compared conditions to
reduce Monte Carlo variance.  These scans support the term “response
spectroscopy”; without them, use “moment-resolved response” in the manuscript.

## 9. Numerical sensitivity and multiseed validation

Run the predeclared time-step and clipping scans on validation data only:

```bash
python scripts/run_numerical_scans.py --config configs/paper_v2_mnist.json --scan dt
python scripts/run_numerical_scans.py --config configs/paper_v2_mnist.json --scan clip
```

Run the full 5 trajectory seeds × 5 readout seeds validation suite:

```bash
python scripts/run_multiseed_locked.py \
  --config configs/paper_v2_mnist.json \
  --split validation
```

A predeclared official-test multiseed suite can be executed once, after locking,
with `--split test --confirm-test-suite`. Treat the whole suite as one locked
confirmatory evaluation and do not change the seed list after observing it.

## 10. Official test, once

Primary model only:

```bash
python scripts/run_locked_protocol.py \
  --config configs/paper_v2_mnist.json \
  --stage test-primary \
  --confirm-test-once
```

For the manuscript ablation tables, run the entire prelocked matrix as one
confirmatory suite:

```bash
python scripts/run_locked_protocol.py \
  --config configs/paper_v2_mnist.json \
  --stage test-matrix \
  --confirm-test-once
```

The matrix command creates `artifacts/TEST_MATRIX_EVALUATED.json`, evaluates
every validation-locked reservoir/moment/sampling-control variant, and writes
`artifacts/test_matrix/test_matrix_summary.csv`.  Within the same prelocked
official-test suite it also evaluates equal logits, validation-fitted calibrated
weights, 30-dimensional stacking, and a development-train-only feature-level
control, writing `artifacts/fusion/test/fusion_eval_summary.csv`.  It copies the
full-60k locked primary readout and predictions to the release paths.  Both test
commands refuse a second run.  Do not use `--force` for manuscript development.

## 11. Fair late-fusion comparison

Fit temperatures, convex weights, and a 30-dimensional stacking readout on
validation logits only:

```bash
python scripts/logits_fusion_fit.py \
  --model K1 path/to/K1_val_features.csv path/to/K1_readout.csv \
  --model K2 path/to/K2_val_features.csv path/to/K2_readout.csv \
  --model K3 path/to/K3_val_features.csv path/to/K3_readout.csv \
  --out artifacts/fusion/validation_fusion.json
```

Apply the frozen fit to test features:

```bash
python scripts/logits_fusion_eval.py \
  --fit artifacts/fusion/validation_fusion.json \
  --model K1 path/to/K1_test_features.csv path/to/K1_readout.csv \
  --model K2 path/to/K2_test_features.csv path/to/K2_readout.csv \
  --model K3 path/to/K3_test_features.csv path/to/K3_readout.csv \
  --out-dir artifacts/fusion/test
```

## 12. Feature dependence and paired statistics

Compute feature-space dependence on training or validation features—not to
select models from official-test geometry:

```bash
python scripts/response_diversity_analysis.py \
  --model K1 K1_val_features.csv K1_val_predictions.csv \
  --model K2 K2_val_features.csv K2_val_predictions.csv \
  --model K3 K3_val_features.csv K3_val_predictions.csv \
  --out-dir artifacts/diversity
```

Outputs include linear CKA, normalized cross-covariance, canonical
correlations, effective rank, condition number, prediction disagreement,
double-fault rate, and wrong-set Jaccard.

For two locked test predictions:

```bash
python scripts/paired_statistics.py \
  --a K2_test_predictions.csv \
  --b DMR_test_predictions.csv \
  --name-a K2 --name-b DMR \
  --bootstrap 10000 \
  --out artifacts/statistics/K2_vs_DMR.json
```

## 13. Fashion-MNIST confirmation

Use `configs/paper_v2_fashion_mnist.json` with Fashion-MNIST IDX files.  Repeat
the split, reservoir construction, validation, lock, and test protocol without
using MNIST test outcomes to change the Fashion-MNIST setup.

## 14. Release artifacts

After the locked run has produced all required files, populate hashes and
environment metadata:

```bash
python scripts/finalize_manifest.py \
  --manifest artifacts/manifest.json \
  --base-url "https://github.com/OWNER/REPO/releases/download/paper-v2"
```

Create a flat directory whose filenames match the relative Release URLs:

```bash
python scripts/prepare_release_assets.py \
  --manifest artifacts/manifest.json \
  --out-dir release_assets/paper-v2
```

Upload the files in that directory to the GitHub Release.  Each required entry
then has a URL and SHA256.  Verify a fresh checkout with:

```bash
python scripts/download_artifacts.py --manifest artifacts/manifest.json --verify-only
```

The required release contents are K1/K2/K3, split CSVs, locked configuration,
final readout, predictions, and environment metadata.  Precomputed features may
be optional compressed assets.

## Manuscript terminology matched by this code

- local single-well quartic confinement for `J2=J4=1`;
- directed recurrent coupling unless a separate symmetric-W experiment is run;
- raw quadratic/fourth-order polynomial observables, not variance/kurtosis;
- central fourth moment and excess kurtosis are separate ablations;
- deterministic fixed-point polynomial surrogate training followed by true
  finite-time stochastic feature extraction;
- “heterogeneous reservoirs” until feature-space decorrelation is quantitatively demonstrated;
- “best observed” unless paired/multiseed statistics establish a stronger claim.
