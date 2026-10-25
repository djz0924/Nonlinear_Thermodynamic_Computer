#pragma once

#include "feature_extractor.hpp"
#include "thermo_params.hpp"

#include <cstdint>
#include <filesystem>
#include <string>

namespace thermo {

// A physical operating condition for thermodynamic response spectroscopy.
// Each condition can override kBT, tf, and J4 while all other parameters are inherited
// from the base ThermoNetworkParams.
struct ResponseCondition {
    double kBT = 0.1;
    double tf = 1.0;
    double J4 = 1.0;
};

// Extract the generalized thermodynamic response spectrum
// Phi(I) = { [E[x], E[x^2], E[x^4]]_{r,c} } for reservoirs r=1..R and
// conditions c=1..C. The output feature dimension is 3*num_neurons*R*C.
FeatureExtractResult run_mnist_extract_response_spectrum(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& base_params,
    int M,
    std::uint64_t seed,
    const std::string& weights_list,
    const std::string& conditions_spec,
    const std::string& input_normalize,
    const std::filesystem::path& normalizer_in,
    const std::filesystem::path& normalizer_out,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);

FeatureExtractResult run_csv_extract_response_spectrum(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& csv_input,
    const std::filesystem::path& csv_labels,
    std::size_t max_samples,
    double csv_scale,
    const ThermoNetworkParams& base_params,
    int M,
    std::uint64_t seed,
    const std::string& weights_list,
    const std::string& conditions_spec,
    const std::string& input_normalize,
    const std::filesystem::path& normalizer_in,
    const std::filesystem::path& normalizer_out,
    const std::string& backend,
    int mpi_rank,
    int mpi_size);

} // namespace thermo
