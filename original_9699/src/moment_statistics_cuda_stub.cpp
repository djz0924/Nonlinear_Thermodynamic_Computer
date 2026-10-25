#include "moment_statistics.hpp"

#include <stdexcept>

namespace thermo {

bool moment_statistics_cuda_available() { return false; }
void moment_statistics_cuda_set_device_for_rank(int) {}
void moment_statistics_cuda_reset_cache() {}

MomentStatistics simulate_moment_statistics_cuda(
    const std::vector<double>&,
    const ThermoNetworkParams&,
    const ThermoWeights&,
    int,
    std::uint64_t) {
    throw std::runtime_error(
        "CUDA paper-v2 moment backend was not compiled. Reconfigure with "
        "-DTHERMO_ENABLE_CUDA=ON.");
}

} // namespace thermo
