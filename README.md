# thermo_cpp_openmp_mpi_general

General thermodynamic response-spectrum framework derived from v9.

Core physical feature map:

```text
Phi(I) = [ E[x], E[x^2], E[x^4] ]
```

`I` can be a vectorized image, sensor vector, material descriptor, table row, or time-series summary.  The code still supports the original IDX/MNIST commands, and adds CSV/vector dataset commands.

## New general CSV modes

```text
extract-features-energy-csv       # CSV/vector dataset -> features.csv with [E[x],E[x^2],E[x^4]]
eval-readout-energy-csv           # online SDE inference from CSV/vector dataset + readout
train-k-readout-energy-csv        # energy-aware trainable K surrogate on CSV/vector dataset
```

CSV input formats:

```text
index,label,x0,x1,...
label,x0,x1,...
```

or feature CSV plus separate label CSV:

```text
--csv-input data/train_x.csv --csv-labels data/train_y.csv
```

Aliases are also accepted:

```text
--data-x PATH -> --csv-input PATH
--data-y PATH -> --csv-labels PATH
--max-samples -> --max-images
```

## Build

```bash
cmake -S . -B build_cuda \
  -DTHERMO_ENABLE_MPI=ON \
  -DTHERMO_ENABLE_CUDA=ON \
  -DCMAKE_CXX_COMPILER=mpicxx \
  -DCMAKE_CUDA_COMPILER=nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80

cmake --build build_cuda -j
```

## 1. Generic CSV feature extraction

```bash
export OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3
unset THERMO_CUDA_DEVICE

mpirun -np 4 \
  --mca pml ob1 \
  --mca btl self,vader,tcp \
  ./build_cuda/thermo_cpp \
  --backend cuda \
  --mode extract-features-energy-csv \
  --out-dir outputs_features_csv_energy_train_M128_4gpu \
  --csv-input data/my_dataset_train.csv \
  --max-samples 60000 \
  --num-neurons 256 \
  --input-dim 784 \
  --output-dim 10 \
  --M 128 \
  --tf 1.0 \
  --kBT 0.1 \
  --sK 1.2 \
  --sW 0.1 \
  --threads 8 \
  --weights-in baselines/current_best/thermo_weights_energy_trainable_k.bin
```

The output is standard feature CSV:

```text
index,label,ex10,...,ex1N,ex20,...,ex2N,ex40,...,ex4N
```

It can be used directly by the existing readout trainer:

```bash
mpirun -np 1 --mca pml ob1 --mca btl self,vader,tcp \
  ./build_cuda/thermo_cpp \
  --mode mnist-train-readout \
  --out-dir outputs_readout_csv_energy_l2f1e3 \
  --features-in outputs_features_csv_energy_train_M128_4gpu/features.csv \
  --readout-out outputs_readout_csv_energy_l2f1e3/readout_weights.csv \
  --epochs 150 \
  --batch-size 128 \
  --lr 0.05 \
  --l2 1e-3 \
  --output-dim 10
```

## 2. Generic CSV online inference

```bash
mpirun -np 4 \
  --mca pml ob1 \
  --mca btl self,vader,tcp \
  ./build_cuda/thermo_cpp \
  --backend cuda \
  --mode eval-readout-energy-csv \
  --out-dir outputs_eval_csv_energy_test_M128_4gpu \
  --csv-input data/my_dataset_test.csv \
  --max-samples 10000 \
  --num-neurons 256 \
  --input-dim 784 \
  --output-dim 10 \
  --M 128 \
  --tf 1.0 \
  --kBT 0.1 \
  --threads 8 \
  --weights-in baselines/current_best/thermo_weights_energy_trainable_k.bin \
  --readout-in outputs_readout_csv_energy_l2f1e3/readout_weights.csv
```

## 3. Generic CSV energy-aware K training

```bash
mpirun -np 1 \
  --mca pml ob1 \
  --mca btl self,vader,tcp \
  ./build_cuda/thermo_cpp \
  --mode train-k-readout-energy-csv \
  --out-dir outputs_train_k_csv_energy_N256_klr001_ep60 \
  --csv-input data/my_dataset_train.csv \
  --max-samples 60000 \
  --num-neurons 256 \
  --input-dim 784 \
  --output-dim 10 \
  --tf 1.0 \
  --kBT 0.1 \
  --sK 1.2 \
  --sW 0.1 \
  --weights-in baselines/current_best/thermo_weights_energy_trainable_k.bin \
  --weights-out outputs_train_k_csv_energy_N256_klr001_ep60/thermo_weights_energy_trainable_k.bin \
  --readout-out outputs_train_k_csv_energy_N256_klr001_ep60/energy_surrogate_readout_weights.csv \
  --epochs 60 \
  --batch-size 128 \
  --k-lr 0.001 \
  --f-lr 0.05 \
  --l2-k 1e-5 \
  --l2-f 1e-3 \
  --threads 8
```

After K training, extract true SDE features again and train a fresh readout.

## 4. Multi-condition thermodynamic response spectrum

Run multiple extractions with different `(kBT, tf)` and concatenate features:

```bash
python scripts/merge_feature_csvs.py \
  --out outputs_features_spectrum_train/features.csv \
  outputs_features_ch1/features.csv \
  outputs_features_ch2/features.csv \
  outputs_features_ch3/features.csv
```

Optionally fit z-score statistics on train and apply to test:

```bash
python scripts/standardize_feature_csv.py \
  --train-in outputs_features_spectrum_train/features.csv \
  --train-out outputs_features_spectrum_train_z/features.csv \
  --stats-out outputs_features_spectrum_train_z/zscore_stats.json \
  --test-in outputs_features_spectrum_test/features.csv \
  --test-out outputs_features_spectrum_test_z/features.csv
```

## 5. Multi-reservoir / multi-K ensemble via feature concatenation

Extract features from several K files / reservoirs:

```bash
# reservoir 1
--weights-in K1.bin --out-dir outputs_features_K1
# reservoir 2
--weights-in K2.bin --out-dir outputs_features_K2
# reservoir 3
--weights-in K3.bin --out-dir outputs_features_K3
```

Then concatenate:

```bash
python scripts/ensemble_feature_concat.py \
  --out outputs_features_ensemble_train/features.csv \
  outputs_features_K1/features.csv \
  outputs_features_K2/features.csv \
  outputs_features_K3/features.csv
```

Train one readout on the concatenated feature space.  This is the recommended generic alternative to patch-local modeling.

---

# V10-general response spectrum extension

This version adds an algorithmic response-spectrum extractor rather than only a data-format extension.

## Principle

For an input vector `I`, define multiple thermodynamic reservoirs

```text
R_r = (K^(r), W^(r), b^(r), J2^(r), J4^(r))
```

and multiple physical operating conditions

```text
Theta_c = (kBT_c, tf_c, J4_c)
```

For each pair `(r,c)`, the Langevin SDE is simulated with reset sampling and the energy/raw-moment block is extracted:

```text
phi_{r,c}(I) = [E[x], E[x^2], E[x^4]]
```

The final response-spectrum feature is

```text
Phi(I) = [phi_{1,1}, ..., phi_{R,C}]
feature_dim = 3 * num_neurons * R * C
```

## New modes

```bash
--mode mnist-extract-response-spectrum
--mode extract-response-spectrum-csv
```

## Key options

```bash
--weights-list K1.bin,K2.bin,K3.bin
--conditions "kBT=0.1,tf=1.0,J4=1.0;kBT=0.05,tf=0.7,J4=1.0"
--input-normalize none|image01|zscore
--normalizer-in input_normalizer.csv
--normalizer-out input_normalizer.csv
```

`--input-normalize image01` is a no-op for IDX images that are already in `[0,1]`. For CSV/tabular data, use `zscore` on the training set and reuse the generated normalizer on the test set.

## Minimal MNIST multi-K experiment

```bash
bash scripts/run_v10_response_spectrum_mnist_K1K2K3.sh
```

This tests the core scientific question:

```text
Do different thermodynamic reservoirs provide complementary nonlinear response bases?
```

The first minimal setting is:

```text
R = 3 reservoirs
C = 1 condition
N = 256
feature_dim = 3 * 256 * 3 * 1 = 2304
```

## Generic CSV example

```bash
export OMP_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=0,1,2,3
unset THERMO_CUDA_DEVICE

mpirun -np 4 --mca pml ob1 --mca btl self,vader,tcp \
  ./build_cuda/thermo_cpp \
  --backend cuda \
  --mode extract-response-spectrum-csv \
  --out-dir outputs_features_response_spectrum_csv_train \
  --csv-input data/my_dataset_train.csv \
  --max-samples 60000 \
  --num-neurons 256 \
  --input-dim 784 \
  --output-dim 10 \
  --M 128 \
  --tf 1.0 \
  --kBT 0.1 \
  --weights-list K1.bin,K2.bin,K3.bin \
  --conditions "kBT=0.1,tf=1.0,J4=1.0" \
  --input-normalize zscore \
  --normalizer-out outputs_features_response_spectrum_csv_train/input_normalizer.csv
```

For the test set, reuse the training normalizer:

```bash
mpirun -np 4 --mca pml ob1 --mca btl self,vader,tcp \
  ./build_cuda/thermo_cpp \
  --backend cuda \
  --mode extract-response-spectrum-csv \
  --out-dir outputs_features_response_spectrum_csv_test \
  --csv-input data/my_dataset_test.csv \
  --max-samples 10000 \
  --num-neurons 256 \
  --input-dim 784 \
  --output-dim 10 \
  --M 128 \
  --tf 1.0 \
  --kBT 0.1 \
  --weights-list K1.bin,K2.bin,K3.bin \
  --conditions "kBT=0.1,tf=1.0,J4=1.0" \
  --input-normalize zscore \
  --normalizer-in outputs_features_response_spectrum_csv_train/input_normalizer.csv
```
