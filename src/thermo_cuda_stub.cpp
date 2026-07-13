#include "thermo_cuda.hpp"

#include <stdexcept>

namespace thermo {

bool thermo_cuda_compiled() { return false; }
std::string thermo_cuda_build_info() { return "CUDA backend: not compiled. Rebuild with -DTHERMO_ENABLE_CUDA=ON"; }
void thermo_cuda_set_device_for_rank(int) {}
void thermo_cuda_reset_cache() {}

void simulate_image_reset_sampling_cuda(
    const std::vector<double>&,
    const ThermoNetworkParams&,
    const ThermoWeights&,
    int,
    std::uint64_t,
    std::vector<double>&) {
    throw std::runtime_error("--backend cuda requested, but this executable was not built with CUDA. Rebuild with -DTHERMO_ENABLE_CUDA=ON and a CUDA compiler (nvcc).");
}


void simulate_image_reset_sampling_moments_cuda(
    const std::vector<double>&,
    const ThermoNetworkParams&,
    const ThermoWeights&,
    int,
    std::uint64_t,
    std::vector<double>&,
    std::vector<double>&) {
    throw std::runtime_error("CUDA backend is not compiled. Rebuild with -DTHERMO_ENABLE_CUDA=ON");
}



void simulate_image_reset_sampling_moments3_cuda(
    const std::vector<double>&,
    const ThermoNetworkParams&,
    const ThermoWeights&,
    int,
    std::uint64_t,
    std::vector<double>&,
    std::vector<double>&,
    std::vector<double>&) {
    throw std::runtime_error("CUDA backend is not compiled. Rebuild with -DTHERMO_ENABLE_CUDA=ON");
}


void simulate_image_reset_sampling_energy_cuda(
    const std::vector<double>&,
    const ThermoNetworkParams&,
    const ThermoWeights&,
    int,
    std::uint64_t,
    std::vector<double>&,
    std::vector<double>&,
    std::vector<double>&) {
    throw std::runtime_error("CUDA backend is not compiled. Rebuild with -DTHERMO_ENABLE_CUDA=ON");
}

} // namespace thermo
