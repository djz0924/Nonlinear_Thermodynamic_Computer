#!/usr/bin/env bash

module load mpi/openmpi-x86_64

export OMP_NUM_THREADS=8
export OMP_PROC_BIND=close
export OMP_PLACES=cores

export CUDA_VISIBLE_DEVICES=0
unset THERMO_CUDA_DEVICE

export BIN="./build_cuda/thermo_cpp"

export TEST_IMAGES="data/mnist/t10k-images-idx3-ubyte"
export TEST_LABELS="data/mnist/t10k-labels-idx1-ubyte"

BASE_DIR="/home/llm/Nonlinear_Thermodynamic_Computer/thermo_single_neuron_reference_model"

export K1="${BASE_DIR}/thermo_cpp_openmp_mpi_v9/outputs_train_k_energy_v9_N256_train60000_from_v5K_klr001_ep60/thermo_weights_energy_trainable_k.bin"

export K2="${BASE_DIR}/thermo_cpp_openmp_mpi_general_v10_response_spectrum/thermo_cpp_openmp_mpi_general/artifacts/weights_60k/K2_60k.bin"

export K3="${BASE_DIR}/thermo_cpp_openmp_mpi_general_v10_response_spectrum/thermo_cpp_openmp_mpi_general/artifacts/weights_60k/K3_60k.bin"

export WEIGHTS_LIST="${K1},${K2},${K3}"
