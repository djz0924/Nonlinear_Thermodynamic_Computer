#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

namespace thermo {

struct FeatureDataset {
    int feature_dim = 0;
    int output_dim = 10;
    std::vector<double> X; // row-major [num_samples, feature_dim]
    std::vector<int> y;    // [num_samples]

    std::size_t num_samples() const { return y.size(); }
};

struct ReadoutModel {
    int feature_dim = 0;
    int output_dim = 10;
    bool standardized = true;
    std::vector<double> feature_mean; // [feature_dim]
    std::vector<double> feature_std;  // [feature_dim]
    std::vector<double> Fout;         // [output_dim, feature_dim]
    std::vector<double> gout;         // [output_dim]
};

struct ReadoutTrainConfig {
    int epochs = 80;
    int batch_size = 128;
    double lr = 0.05;
    double l2 = 1.0e-4;
    std::uint64_t seed = 20260609ULL;
    bool standardize = true;
};

struct ReadoutTrainResult {
    double final_loss = 0.0;
    double final_accuracy = 0.0;
};

FeatureDataset load_feature_csv(const std::filesystem::path& features_path, int output_dim = 10);
void save_readout_model_csv(const std::filesystem::path& path, const ReadoutModel& model);
ReadoutModel load_readout_model_csv(const std::filesystem::path& path);

void save_feature_scaler_csv(const std::filesystem::path& path, const ReadoutModel& model);

struct FeatureFileEvalResult {
    std::size_t count = 0;
    std::size_t correct = 0;
    double accuracy = 0.0;
};

FeatureFileEvalResult evaluate_feature_file_readout(
    const std::filesystem::path& features_in,
    const std::filesystem::path& readout_in,
    const std::filesystem::path& out_dir,
    int output_dim = 10);

ReadoutTrainResult train_softmax_readout(
    const FeatureDataset& ds,
    const ReadoutTrainConfig& cfg,
    const std::filesystem::path& readout_out,
    const std::filesystem::path& log_csv,
    int mpi_rank = 0);

int predict_readout_class(
    const std::vector<double>& feature,
    const ReadoutModel& model,
    std::vector<double>* scores_out = nullptr);

double evaluate_readout_accuracy(const FeatureDataset& ds, const ReadoutModel& model);

} // namespace thermo
