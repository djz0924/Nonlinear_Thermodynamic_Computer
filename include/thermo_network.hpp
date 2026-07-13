#pragma once

#include "thermo_params.hpp"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace thermo {

ThermoWeights init_random_weights(
    const ThermoNetworkParams& p,
    std::uint64_t seed,
    double sW = 0.15,
    double sK = 0.10,
    double sB = 0.02,
    double sF = 0.10);

void simulate_image_reset_sampling(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x);

// V7 distributional feature primitive. Returns both E[x_i(t_f)] and Var[x_i(t_f)]
// across reset-sampling replicas for one input image.
void simulate_image_reset_sampling_moments(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x);

// V7 distributional feature primitive. Returns E[x_i(t_f)], Var[x_i(t_f)],
// and the third central moment mu3_i = E[(x_i - E[x_i])^3].
void simulate_image_reset_sampling_moments3(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x,
    std::vector<double>& mu3_x);


// V8 energy/raw-moment feature primitive. Returns E[x_i], E[x_i^2], and E[x_i^4].
// These are aligned with the quadratic/quartic thermodynamic potential terms.
void simulate_image_reset_sampling_energy(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& ex1,
    std::vector<double>& ex2,
    std::vector<double>& ex4);

int predict_class(
    const std::vector<double>& mean_x,
    const ThermoWeights& w,
    std::vector<double>* scores_out = nullptr);

void run_network_demo(
    const std::filesystem::path& out_dir,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    int mpi_rank,
    int mpi_size);

struct MnistForwardResult {
    std::size_t count = 0;
    std::size_t correct = 0;
    double accuracy = 0.0;
    double elapsed_sec = 0.0;
};

MnistForwardResult run_mnist_forward_random_weights(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    int mpi_rank,
    int mpi_size);

} // namespace thermo
