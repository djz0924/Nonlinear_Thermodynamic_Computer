#pragma once

#include "thermo_params.hpp"

#include <cstdint>
#include <filesystem>

namespace thermo {

struct TrainableKConfig {
    int epochs = 30;
    int batch_size = 128;
    double k_lr = 0.01;
    double f_lr = 0.05;
    double l2_k = 1.0e-5;
    double l2_f = 1.0e-4;
    bool train_bias = true;
    bool zero_recurrent_w = false;
    std::uint64_t seed = 20260609ULL;
};

struct TrainableKResult {
    std::size_t count = 0;
    double final_loss = 0.0;
    double final_accuracy = 0.0;
    double elapsed_sec = 0.0;
};

TrainableKResult run_mnist_train_k_readout(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    const std::filesystem::path& readout_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const TrainableKConfig& cfg,
    int mpi_rank);

TrainableKResult run_mnist_train_k_readout_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    const std::filesystem::path& readout_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const TrainableKConfig& cfg,
    int mpi_rank);

TrainableKResult run_csv_train_k_readout_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& csv_input,
    const std::filesystem::path& csv_labels,
    std::size_t max_samples,
    double csv_scale,
    const ThermoNetworkParams& p,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    const std::filesystem::path& readout_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const TrainableKConfig& cfg,
    int mpi_rank);

} // namespace thermo
