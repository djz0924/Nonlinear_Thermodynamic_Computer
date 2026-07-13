#pragma once

#include "thermo_params.hpp"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace thermo {

struct ResponseStats {
    std::vector<double> I;
    std::vector<double> mean;
    std::vector<double> stddev;
    std::vector<double> sem;
    std::vector<double> ci95;
};

struct SingleRunConfig {
    int M = 4096;
    int num_inputs = 81;
    double I_min = -5.0;
    double I_max = 5.0;
    std::uint64_t seed = 20260609ULL;
    int mpi_rank = 0;
    int mpi_size = 1;
};

ResponseStats simulate_single_response_omp_mpi(
    const std::vector<double>& I_values,
    const SingleNeuronParams& p,
    int M_total,
    std::uint64_t seed,
    int mpi_rank,
    int mpi_size,
    int stream_tag);

void save_single_response_csv(
    const std::filesystem::path& path,
    const ResponseStats& quad,
    const ResponseStats& quart,
    int M,
    const SingleNeuronParams& p_quad,
    const SingleNeuronParams& p_quart,
    int mpi_rank);

void save_single_response_wide_csv(
    const std::filesystem::path& path,
    const ResponseStats& quad,
    const ResponseStats& quart,
    const SingleNeuronParams& p_quad,
    int mpi_rank);

void save_sampling_error_csv(
    const std::filesystem::path& path,
    const std::vector<double>& I_values,
    const SingleNeuronParams& p,
    const std::vector<int>& M_list,
    std::uint64_t seed,
    int mpi_rank,
    int mpi_size);

void run_single_dt_convergence(
    const std::filesystem::path& out_dir,
    const std::vector<double>& I_values,
    const SingleNeuronParams& base_params,
    int M,
    const std::vector<double>& dt_list,
    std::uint64_t seed,
    int mpi_rank,
    int mpi_size);

} // namespace thermo
