#pragma once

#include "thermo_params.hpp"
#include "readout_trainer.hpp"

#include <string>

#include <cstdint>
#include <filesystem>

namespace thermo {

void save_thermo_weights_binary(const std::filesystem::path& path, const ThermoWeights& w);
ThermoWeights load_thermo_weights_binary(const std::filesystem::path& path);

struct FeatureExtractResult {
    std::size_t count = 0;
    double elapsed_sec = 0.0;
};

FeatureExtractResult run_mnist_extract_features(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);

struct EvalReadoutResult {
    std::size_t count = 0;
    std::size_t correct = 0;
    double accuracy = 0.0;
    double elapsed_sec = 0.0;
};

struct FeatureRepeatabilityResult {
    std::size_t count = 0;
    int repeats = 0;
    double mean_within_mse = 0.0;
    double between_image_mse = 0.0;
    double signal_to_noise = 0.0;
    double elapsed_sec = 0.0;
};

FeatureRepeatabilityResult run_mnist_feature_repeatability(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    int repeats,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);

EvalReadoutResult run_mnist_eval_readout(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& readout_in,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);

// V7: extract distributional features [mean_x, var_x] with feature dimension 2*num_neurons.
FeatureExtractResult run_mnist_extract_features_moments(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);

// V7: evaluate a readout whose feature dimension is 2*num_neurons using [mean_x, var_x].
EvalReadoutResult run_mnist_eval_readout_moments(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& readout_in,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);


// V7: extract distributional features [mean_x, var_x, mu3_x] with feature dimension 3*num_neurons.
FeatureExtractResult run_mnist_extract_features_moments3(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);

// V7: evaluate a readout whose feature dimension is 3*num_neurons using [mean_x, var_x, mu3_x].
EvalReadoutResult run_mnist_eval_readout_moments3(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& readout_in,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);


// V8: extract thermodynamic energy/raw-moment features [E[x], E[x^2], E[x^4]].
FeatureExtractResult run_mnist_extract_features_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);

// V8: evaluate readout with thermodynamic energy/raw-moment features [E[x], E[x^2], E[x^4]].
EvalReadoutResult run_mnist_eval_readout_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& readout_in,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);

// Generic CSV/vector dataset variants for universal thermodynamic response spectroscopy.
FeatureExtractResult run_csv_extract_features_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& csv_input,
    const std::filesystem::path& csv_labels,
    std::size_t max_samples,
    double csv_scale,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);

EvalReadoutResult run_csv_eval_readout_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& csv_input,
    const std::filesystem::path& csv_labels,
    std::size_t max_samples,
    double csv_scale,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& readout_in,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);

} // namespace thermo
