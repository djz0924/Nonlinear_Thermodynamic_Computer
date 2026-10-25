#pragma once

#include "thermo_params.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace thermo {

enum class MomentBasis {
    Raw1,
    Raw12,
    Raw124,
    Central124,
    Shape
};

struct MomentStatistics {
    int num_neurons = 0;
    int replicas = 0;
    std::vector<double> ex1;
    std::vector<double> ex2;
    std::vector<double> ex3;
    std::vector<double> ex4;

    std::uint64_t clip_events = 0;
    std::uint64_t total_updates = 0;
    double max_abs_pre_boundary = 0.0;
    double max_abs_final = 0.0;

    double clip_fraction() const {
        return total_updates == 0
                   ? 0.0
                   : static_cast<double>(clip_events) /
                         static_cast<double>(total_updates);
    }
};

MomentBasis parse_moment_basis(const std::string& text);
std::string moment_basis_name(MomentBasis basis);
int moment_basis_channels(MomentBasis basis);

MomentStatistics simulate_moment_statistics_cpu(
    const std::vector<double>& input,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed);

bool moment_statistics_cuda_available();
void moment_statistics_cuda_set_device_for_rank(int mpi_rank);
void moment_statistics_cuda_reset_cache();

MomentStatistics simulate_moment_statistics_cuda(
    const std::vector<double>& input,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed);

std::vector<double> build_moment_features(
    const MomentStatistics& stats,
    MomentBasis basis,
    double epsilon = 1.0e-12);

} // namespace thermo
