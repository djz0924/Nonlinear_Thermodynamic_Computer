#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace thermo {

struct MnistDataset {
    int rows = 0;
    int cols = 0;
    std::vector<std::vector<double>> images; // normalized to [0,1]
    std::vector<std::uint8_t> labels;
};

MnistDataset load_mnist_idx(
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images = 0);

// Generic CSV dataset loader. Supported formats:
// 1) Single CSV with header: index,label,x0,x1,... or label,x0,x1,...
// 2) Feature CSV with header: index,x0,x1,... or x0,x1,... plus separate label CSV.
// The returned images vectors are not normalized internally; provide pre-normalized
// values or use --csv-scale in main when requested.
MnistDataset load_csv_dataset(
    const std::filesystem::path& features_path,
    const std::filesystem::path& labels_path = {},
    std::size_t max_samples = 0,
    double scale = 1.0);

} // namespace thermo
