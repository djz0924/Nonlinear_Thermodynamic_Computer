#include "readout_trainer.hpp"

#include <cmath>
#include <filesystem>
#include <iostream>

int main() {
    thermo::FeatureDataset ds;
    ds.feature_dim = 2;
    ds.output_dim = 2;
    ds.X = {
        1.0, 2.0,
        3.0, 4.0,
        5.0, 8.0,
    };
    ds.y = {0, 1, 0};

    thermo::ReadoutTrainConfig cfg;
    cfg.epochs = 0;
    cfg.batch_size = 3;
    cfg.lr = 0.01;
    cfg.l2 = 0.0;
    cfg.seed = 123;
    cfg.standardize = true;

    const std::filesystem::path out_dir = "test_readout_standardization_tmp";
    std::filesystem::remove_all(out_dir);
    std::filesystem::create_directories(out_dir);
    const auto model_path = out_dir / "readout.csv";
    thermo::train_softmax_readout(ds, cfg, model_path, out_dir / "log.csv", 0);
    const auto model = thermo::load_readout_model_csv(model_path);

    const double expected_mean0 = 3.0;
    const double expected_mean1 = 14.0 / 3.0;
    const double expected_std0 = 2.0;
    const double expected_std1 = std::sqrt(28.0 / 3.0);
    const double tolerance = 1e-12;
    const bool ok =
        std::abs(model.feature_mean[0] - expected_mean0) < tolerance &&
        std::abs(model.feature_mean[1] - expected_mean1) < tolerance &&
        std::abs(model.feature_std[0] - expected_std0) < tolerance &&
        std::abs(model.feature_std[1] - expected_std1) < tolerance;
    std::filesystem::remove_all(out_dir);
    if (!ok) {
        std::cerr << "Feature standardization is incorrect\n";
        return 1;
    }
    return 0;
}
