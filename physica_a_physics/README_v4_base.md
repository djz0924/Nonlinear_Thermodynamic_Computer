# thermo_cpp_openmp_mpi_v4

V4 extends the OpenMP+MPI thermodynamic-computing prototype with an optional CUDA trajectory backend.

Current CPU baseline from V3:

```text
N=192, sK=1.2, kBT=0.1, sW=0.1, M_test=128
MNIST full test accuracy = 91.18%
```

V4 goal:

1. Keep all V3 CPU/OpenMP/MPI modes working.
2. Add `--backend cuda` for MNIST feature extraction, readout evaluation, and feature repeatability.
3. Use CUDA to accelerate the expensive reset-sampling trajectory simulation.
4. Enable larger sweeps such as N=256/384/512.

Important: V4 accelerates the dynamics. It does not guarantee >99% accuracy by itself. The current model is still fixed random reservoir + linear readout. Reaching >99% on MNIST will likely require much larger reservoirs and/or training `K/W/b`, data augmentation, or a more expressive readout. Use V4 to search larger configurations first.

## Build

### CPU-only build

```bash
cmake -S . -B build_cpu \
  -DTHERMO_ENABLE_MPI=ON \
  -DTHERMO_ENABLE_CUDA=OFF \
  -DCMAKE_CXX_COMPILER=mpicxx

cmake --build build_cpu -j
```

### CUDA build

Use this when `nvcc` is available. For a known GPU architecture, replace `86` with your architecture, e.g. 75, 80, 86, 89, 90.

```bash
cmake -S . -B build_cuda \
  -DTHERMO_ENABLE_MPI=ON \
  -DTHERMO_ENABLE_CUDA=ON \
  -DCMAKE_CXX_COMPILER=mpicxx \
  -DCMAKE_CUDA_COMPILER=nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=86

cmake --build build_cuda -j
```

Check CUDA devices:

```bash
./build_cuda/thermo_cpp --mode cuda-info
```

## CUDA backend usage

Add `--backend cuda` to these modes:

```text
mnist-extract-features
mnist-eval-readout
mnist-feature-repeatability
```

Readout training from saved features is CPU-side and unchanged:

```text
mnist-train-readout
mnist-eval-feature-file
```

### One GPU

Use one MPI rank to avoid multiple ranks fighting for the same GPU:

```bash
export OMP_NUM_THREADS=8
export MPI_NP=1
bash scripts/run_gpu_reproduce_n192.sh
```

### Multiple GPUs

Use one MPI rank per GPU. V4 automatically maps global MPI rank to CUDA device by `rank % visible_device_count`.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
export MPI_NP=4
export OMP_NUM_THREADS=8
bash scripts/run_gpu_reproduce_n192.sh
```

To force a single device manually:

```bash
export THERMO_CUDA_DEVICE=0
```

## Reproduce the N=192 baseline with CUDA

```bash
bash scripts/run_gpu_reproduce_n192.sh
```

This creates:

```text
outputs_features_train_v4_gpu_60000_N192_sK12_kBT01_sW01/
outputs_readout_v4_gpu_60000_N192_sK12_kBT01_sW01/
outputs_eval_test_v4_gpu_60000_N192_sK12_kBT01_sW01_M128_full/
```

Because CUDA uses a different random-number generator from the CPU implementation, exact accuracy may not be bit-identical to V3 CPU. It should be statistically comparable after extracting features and training the readout with the CUDA backend.

## Stage-1 search for higher accuracy

Run a larger random-reservoir sweep using CUDA:

```bash
export MPI_NP=1          # one GPU; set to number of GPUs if using multi-GPU
export MAX_TRAIN=10000   # screen candidates first
export MAX_TEST=2000
bash scripts/run_gpu_search_stage1.sh
```

If a candidate is good, rerun it with:

```bash
export MAX_TRAIN=60000
export MAX_TEST=10000
```

Recommended first search space:

```text
N in {256, 384, 512}
sK in {1.2, 1.6, 2.0}
kBT in {0.1, 0.05}
sW = 0.1
M_train = 64
M_test = 128
```

Parse results:

```bash
python3 scripts/summarize_runs.py outputs_eval*/mnist_eval_readout_summary.csv
```

## Suggested path toward >99%

The 91.18% result used only 192 random reservoir features. For >99%, try this staged plan:

1. CUDA random-reservoir search: N=256/384/512/1024, tune `sK`, `kBT`, `sW`, `l2`.
2. If random readout-only saturates below 95--98%, add trainable input coupling `K` or structured feature ensembles.
3. Add confusion matrix/class-wise diagnostics to identify weak digits.
4. Move the best GPU settings toward CUDA/C++ training of `K/W/b`, or a genetic/evolutionary search over `K` blocks.

