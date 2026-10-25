#include "thermo_cuda.hpp"

#include "moment_statistics.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace thermo {

bool thermo_cuda_compiled() { return true; }

std::string thermo_cuda_build_info() {
    int count = 0;
    const cudaError_t error = cudaGetDeviceCount(&count);
    if (error != cudaSuccess) {
        return std::string("CUDA backend compiled, but cudaGetDeviceCount failed: ") +
               cudaGetErrorString(error);
    }
    std::ostringstream out;
    out << "CUDA backend compiled. Visible CUDA devices: " << count;
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp property{};
        if (cudaGetDeviceProperties(&property, device) == cudaSuccess) {
            out << "\n  device " << device << ": " << property.name
                << ", cc " << property.major << '.' << property.minor
                << ", global_mem_GB "
                << static_cast<double>(property.totalGlobalMem) / 1.0e9;
        }
    }
    return out.str();
}

void thermo_cuda_set_device_for_rank(int mpi_rank) {
    moment_statistics_cuda_set_device_for_rank(mpi_rank);
}

void thermo_cuda_reset_cache() {
    moment_statistics_cuda_reset_cache();
}

void simulate_image_reset_sampling_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x) {
    const MomentStatistics stats =
        simulate_moment_statistics_cuda(image, p, w, M, seed);
    mean_x = stats.ex1;
}

void simulate_image_reset_sampling_moments_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x) {
    const MomentStatistics stats =
        simulate_moment_statistics_cuda(image, p, w, M, seed);
    mean_x = stats.ex1;
    var_x.resize(stats.ex1.size());
    for (std::size_t i = 0; i < stats.ex1.size(); ++i) {
        var_x[i] = std::max(0.0, stats.ex2[i] - stats.ex1[i] * stats.ex1[i]);
    }
}

void simulate_image_reset_sampling_moments3_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x,
    std::vector<double>& mu3_x) {
    const MomentStatistics stats =
        simulate_moment_statistics_cuda(image, p, w, M, seed);
    mean_x = stats.ex1;
    var_x.resize(stats.ex1.size());
    mu3_x.resize(stats.ex1.size());
    for (std::size_t i = 0; i < stats.ex1.size(); ++i) {
        const double mean = stats.ex1[i];
        var_x[i] = std::max(0.0, stats.ex2[i] - mean * mean);
        mu3_x[i] = stats.ex3[i] - 3.0 * mean * stats.ex2[i] +
                   2.0 * mean * mean * mean;
    }
}

void simulate_image_reset_sampling_energy_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& ex1,
    std::vector<double>& ex2,
    std::vector<double>& ex4) {
    const MomentStatistics stats =
        simulate_moment_statistics_cuda(image, p, w, M, seed);
    ex1 = stats.ex1;
    ex2 = stats.ex2;
    ex4 = stats.ex4;
}

} // namespace thermo
