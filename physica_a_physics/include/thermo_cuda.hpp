#pragma once

#include "thermo_params.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace thermo {

bool thermo_cuda_compiled();
std::string thermo_cuda_build_info();
void thermo_cuda_set_device_for_rank(int mpi_rank);
void thermo_cuda_reset_cache();

void simulate_image_reset_sampling_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x);

void simulate_image_reset_sampling_moments_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x);

void simulate_image_reset_sampling_moments3_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x,
    std::vector<double>& mu3_x);


// V8 CUDA primitive for energy/raw-moment features [E[x], E[x^2], E[x^4]].
void simulate_image_reset_sampling_energy_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& ex1,
    std::vector<double>& ex2,
    std::vector<double>& ex4);


// P1-C: moment and clipping diagnostics from SAME stochastic trajectories.
void simulate_image_reset_sampling_diagnostics_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& ex1,
    std::vector<double>& ex2,
    std::vector<double>& ex3,
    std::vector<double>& ex4,
    std::uint64_t& clip_hits);

} // namespace thermo
