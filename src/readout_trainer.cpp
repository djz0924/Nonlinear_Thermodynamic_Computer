#include "readout_trainer.hpp"
#include "csv_writer.hpp"
#include "rng.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace thermo {

namespace {

std::vector<std::string> split_csv_simple(const std::string& line) {
    std::vector<std::string> out;
    std::string item;
    std::stringstream ss(line);
    while (std::getline(ss, item, ',')) out.push_back(item);
    return out;
}

std::vector<double> softmax_from_scores(const std::vector<double>& scores) {
    const double m = *std::max_element(scores.begin(), scores.end());
    std::vector<double> p(scores.size(), 0.0);
    double sum = 0.0;
    for (std::size_t i = 0; i < scores.size(); ++i) {
        p[i] = std::exp(scores[i] - m);
        sum += p[i];
    }
    if (sum <= 0.0 || !std::isfinite(sum)) throw std::runtime_error("softmax sum is invalid");
    for (double& v : p) v /= sum;
    return p;
}

void compute_standardization(const FeatureDataset& ds, ReadoutModel& model) {
    const int D = ds.feature_dim;
    const std::size_t N = ds.num_samples();
    model.feature_mean.assign(static_cast<std::size_t>(D), 0.0);
    model.feature_std.assign(static_cast<std::size_t>(D), 1.0);
    if (N == 0) return;
    for (std::size_t n = 0; n < N; ++n) {
        const std::size_t row = n * static_cast<std::size_t>(D);
        for (int d = 0; d < D; ++d) model.feature_mean[static_cast<std::size_t>(d)] += ds.X[row + static_cast<std::size_t>(d)];
    }
    for (double& v : model.feature_mean) v /= static_cast<double>(N);
    for (std::size_t n = 0; n < N; ++n) {
        const std::size_t row = n * static_cast<std::size_t>(D);
        for (int d = 0; d < D; ++d) {
            const double z = ds.X[row + static_cast<std::size_t>(d)] - model.feature_mean[static_cast<std::size_t>(d)];
            model.feature_std[static_cast<std::size_t>(d)] += z * z;
        }
    }
    for (int d = 0; d < D; ++d) {
        double v = model.feature_std[static_cast<std::size_t>(d)] / static_cast<double>(std::max<std::size_t>(1, N - 1));
        v = std::sqrt(std::max(0.0, v));
        if (v < 1.0e-12) v = 1.0;
        model.feature_std[static_cast<std::size_t>(d)] = v;
    }
}

void transform_feature_row(const double* x, const ReadoutModel& model, std::vector<double>& z) {
    const int D = model.feature_dim;
    z.resize(static_cast<std::size_t>(D));
    if (model.standardized) {
        for (int d = 0; d < D; ++d) {
            z[static_cast<std::size_t>(d)] = (x[d] - model.feature_mean[static_cast<std::size_t>(d)]) / model.feature_std[static_cast<std::size_t>(d)];
        }
    } else {
        for (int d = 0; d < D; ++d) z[static_cast<std::size_t>(d)] = x[d];
    }
}

void compute_scores(const std::vector<double>& z, const ReadoutModel& model, std::vector<double>& scores) {
    scores.assign(static_cast<std::size_t>(model.output_dim), 0.0);
    for (int c = 0; c < model.output_dim; ++c) {
        double s = model.gout[static_cast<std::size_t>(c)];
        const std::size_t row = static_cast<std::size_t>(c) * static_cast<std::size_t>(model.feature_dim);
        for (int d = 0; d < model.feature_dim; ++d) {
            s += model.Fout[row + static_cast<std::size_t>(d)] * z[static_cast<std::size_t>(d)];
        }
        scores[static_cast<std::size_t>(c)] = s;
    }
}

double loss_and_accuracy(const FeatureDataset& ds, const ReadoutModel& model, double l2, double* acc_out) {
    const std::size_t N = ds.num_samples();
    const int D = ds.feature_dim;
    if (N == 0) {
        if (acc_out) *acc_out = 0.0;
        return 0.0;
    }
    std::vector<double> z, scores;
    double loss = 0.0;
    std::size_t correct = 0;
    for (std::size_t n = 0; n < N; ++n) {
        transform_feature_row(&ds.X[n * static_cast<std::size_t>(D)], model, z);
        compute_scores(z, model, scores);
        auto prob = softmax_from_scores(scores);
        const int y = ds.y[n];
        loss += -std::log(std::max(1.0e-300, prob[static_cast<std::size_t>(y)]));
        const int pred = static_cast<int>(std::distance(scores.begin(), std::max_element(scores.begin(), scores.end())));
        if (pred == y) ++correct;
    }
    loss /= static_cast<double>(N);
    double reg = 0.0;
    for (double w : model.Fout) reg += w * w;
    loss += 0.5 * l2 * reg;
    if (acc_out) *acc_out = static_cast<double>(correct) / static_cast<double>(N);
    return loss;
}

} // namespace

FeatureDataset load_feature_csv(const std::filesystem::path& features_path, int output_dim) {
    std::ifstream in(features_path);
    if (!in) throw std::runtime_error("Cannot open feature CSV: " + features_path.string());
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("Empty feature CSV: " + features_path.string());
    const auto header = split_csv_simple(line);
    if (header.size() < 3 || header[0] != "index" || header[1] != "label") {
        throw std::runtime_error("Expected feature CSV header: index,label,f0,...");
    }
    const int D = static_cast<int>(header.size()) - 2;
    FeatureDataset ds;
    ds.feature_dim = D;
    ds.output_dim = output_dim;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_simple(line);
        if (static_cast<int>(cols.size()) != D + 2) throw std::runtime_error("Malformed feature row in " + features_path.string());
        const int y = std::stoi(cols[1]);
        if (y < 0 || y >= output_dim) throw std::runtime_error("Label outside output_dim in feature CSV");
        ds.y.push_back(y);
        for (int d = 0; d < D; ++d) ds.X.push_back(std::stod(cols[static_cast<std::size_t>(d + 2)]));
    }
    return ds;
}

void save_readout_model_csv(const std::filesystem::path& path, const ReadoutModel& model) {
    CsvWriter csv(path);
    csv.row({"section", "i", "j", "value"});
    csv.values("meta", "output_dim", "", model.output_dim);
    csv.values("meta", "feature_dim", "", model.feature_dim);
    csv.values("meta", "standardized", "", model.standardized ? 1 : 0);
    for (int d = 0; d < model.feature_dim; ++d) csv.values("feature_mean", d, "", model.feature_mean[static_cast<std::size_t>(d)]);
    for (int d = 0; d < model.feature_dim; ++d) csv.values("feature_std", d, "", model.feature_std[static_cast<std::size_t>(d)]);
    for (int c = 0; c < model.output_dim; ++c) {
        for (int d = 0; d < model.feature_dim; ++d) {
            csv.values("Fout", c, d, model.Fout[static_cast<std::size_t>(c) * model.feature_dim + static_cast<std::size_t>(d)]);
        }
    }
    for (int c = 0; c < model.output_dim; ++c) csv.values("gout", c, "", model.gout[static_cast<std::size_t>(c)]);
}


void save_feature_scaler_csv(const std::filesystem::path& path, const ReadoutModel& model) {
    CsvWriter csv(path);
    csv.row({"feature_id", "mean", "std", "standardized"});
    for (int d = 0; d < model.feature_dim; ++d) {
        csv.values(d,
                   model.feature_mean[static_cast<std::size_t>(d)],
                   model.feature_std[static_cast<std::size_t>(d)],
                   model.standardized ? 1 : 0);
    }
}

ReadoutModel load_readout_model_csv(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open readout model CSV: " + path.string());
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("Empty readout model CSV: " + path.string());
    ReadoutModel model;
    struct Entry { std::string section; std::string i; std::string j; double value; };
    std::vector<Entry> entries;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cols = split_csv_simple(line);
        if (cols.size() != 4) throw std::runtime_error("Malformed row in readout model CSV");
        entries.push_back({cols[0], cols[1], cols[2], std::stod(cols[3])});
        if (cols[0] == "meta" && cols[1] == "output_dim") model.output_dim = static_cast<int>(std::llround(std::stod(cols[3])));
        if (cols[0] == "meta" && cols[1] == "feature_dim") model.feature_dim = static_cast<int>(std::llround(std::stod(cols[3])));
        if (cols[0] == "meta" && cols[1] == "standardized") model.standardized = (std::llround(std::stod(cols[3])) != 0);
    }
    if (model.output_dim <= 0 || model.feature_dim <= 0) throw std::runtime_error("Invalid readout model metadata");
    model.feature_mean.assign(static_cast<std::size_t>(model.feature_dim), 0.0);
    model.feature_std.assign(static_cast<std::size_t>(model.feature_dim), 1.0);
    model.Fout.assign(static_cast<std::size_t>(model.output_dim) * model.feature_dim, 0.0);
    model.gout.assign(static_cast<std::size_t>(model.output_dim), 0.0);
    for (const auto& e : entries) {
        if (e.section == "feature_mean") model.feature_mean[static_cast<std::size_t>(std::stoi(e.i))] = e.value;
        else if (e.section == "feature_std") model.feature_std[static_cast<std::size_t>(std::stoi(e.i))] = e.value;
        else if (e.section == "Fout") {
            const int c = std::stoi(e.i);
            const int d = std::stoi(e.j);
            model.Fout[static_cast<std::size_t>(c) * model.feature_dim + static_cast<std::size_t>(d)] = e.value;
        } else if (e.section == "gout") model.gout[static_cast<std::size_t>(std::stoi(e.i))] = e.value;
    }
    return model;
}

ReadoutTrainResult train_softmax_readout(
    const FeatureDataset& ds,
    const ReadoutTrainConfig& cfg,
    const std::filesystem::path& readout_out,
    const std::filesystem::path& log_csv,
    int mpi_rank) {

    if (mpi_rank != 0) return {};
    if (ds.num_samples() == 0) throw std::runtime_error("Cannot train readout on empty feature dataset");
    const int D = ds.feature_dim;
    const int C = ds.output_dim;

    ReadoutModel model;
    model.feature_dim = D;
    model.output_dim = C;
    model.standardized = cfg.standardize;
    compute_standardization(ds, model);
    if (!cfg.standardize) {
        std::fill(model.feature_mean.begin(), model.feature_mean.end(), 0.0);
        std::fill(model.feature_std.begin(), model.feature_std.end(), 1.0);
    }
    model.Fout.assign(static_cast<std::size_t>(C) * D, 0.0);
    model.gout.assign(static_cast<std::size_t>(C), 0.0);

    GaussianRng rng(cfg.seed + 3333ULL);
    const double init_scale = 0.01 / std::sqrt(static_cast<double>(std::max(1, D)));
    for (double& v : model.Fout) v = init_scale * rng.normal();

    std::vector<std::size_t> order(ds.num_samples());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 shuffle_rng(splitmix64(cfg.seed + 7777ULL));

    CsvWriter log(log_csv);
    log.row({"epoch", "loss", "accuracy", "lr", "l2", "batch_size"});

    std::vector<double> z, scores, prob;
    std::vector<double> gradW(static_cast<std::size_t>(C) * D, 0.0);
    std::vector<double> gradb(static_cast<std::size_t>(C), 0.0);

    for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), shuffle_rng);
        for (std::size_t start = 0; start < order.size(); start += static_cast<std::size_t>(cfg.batch_size)) {
            const std::size_t end = std::min(order.size(), start + static_cast<std::size_t>(cfg.batch_size));
            const double invB = 1.0 / static_cast<double>(end - start);
            std::fill(gradW.begin(), gradW.end(), 0.0);
            std::fill(gradb.begin(), gradb.end(), 0.0);

            for (std::size_t pos = start; pos < end; ++pos) {
                const std::size_t n = order[pos];
                transform_feature_row(&ds.X[n * static_cast<std::size_t>(D)], model, z);
                compute_scores(z, model, scores);
                prob = softmax_from_scores(scores);
                prob[static_cast<std::size_t>(ds.y[n])] -= 1.0;
                for (int c = 0; c < C; ++c) {
                    const double pc = prob[static_cast<std::size_t>(c)] * invB;
                    gradb[static_cast<std::size_t>(c)] += pc;
                    const std::size_t row = static_cast<std::size_t>(c) * D;
                    for (int d = 0; d < D; ++d) gradW[row + static_cast<std::size_t>(d)] += pc * z[static_cast<std::size_t>(d)];
                }
            }
            for (std::size_t i = 0; i < model.Fout.size(); ++i) {
                model.Fout[i] -= cfg.lr * (gradW[i] + cfg.l2 * model.Fout[i]);
            }
            for (std::size_t c = 0; c < model.gout.size(); ++c) model.gout[c] -= cfg.lr * gradb[c];
        }
        double acc = 0.0;
        const double loss = loss_and_accuracy(ds, model, cfg.l2, &acc);
        log.values(epoch, loss, acc, cfg.lr, cfg.l2, cfg.batch_size);
        if (epoch == 1 || epoch == cfg.epochs || epoch % 10 == 0) {
            std::cout << "readout epoch " << epoch << "/" << cfg.epochs
                      << " loss=" << loss << " acc=" << acc << '\n';
        }
    }

    double acc = 0.0;
    const double loss = loss_and_accuracy(ds, model, cfg.l2, &acc);
    save_readout_model_csv(readout_out, model);
    const auto scaler_path = readout_out.parent_path().empty()
                             ? std::filesystem::path("feature_scaler.csv")
                             : (readout_out.parent_path() / "feature_scaler.csv");
    save_feature_scaler_csv(scaler_path, model);
    return {loss, acc};
}

int predict_readout_class(const std::vector<double>& feature, const ReadoutModel& model, std::vector<double>* scores_out) {
    if (static_cast<int>(feature.size()) != model.feature_dim) throw std::runtime_error("readout feature size mismatch");
    std::vector<double> z, scores;
    transform_feature_row(feature.data(), model, z);
    compute_scores(z, model, scores);
    const int pred = static_cast<int>(std::distance(scores.begin(), std::max_element(scores.begin(), scores.end())));
    if (scores_out) *scores_out = scores;
    return pred;
}

double evaluate_readout_accuracy(const FeatureDataset& ds, const ReadoutModel& model) {
    if (ds.feature_dim != model.feature_dim) throw std::runtime_error("feature_dim mismatch in evaluate_readout_accuracy");
    std::size_t correct = 0;
    std::vector<double> feature(static_cast<std::size_t>(ds.feature_dim));
    for (std::size_t n = 0; n < ds.num_samples(); ++n) {
        std::copy_n(&ds.X[n * static_cast<std::size_t>(ds.feature_dim)], ds.feature_dim, feature.begin());
        if (predict_readout_class(feature, model, nullptr) == ds.y[n]) ++correct;
    }
    return ds.num_samples() ? static_cast<double>(correct) / static_cast<double>(ds.num_samples()) : 0.0;
}


FeatureFileEvalResult evaluate_feature_file_readout(
    const std::filesystem::path& features_in,
    const std::filesystem::path& readout_in,
    const std::filesystem::path& out_dir,
    int output_dim) {

    FeatureDataset ds = load_feature_csv(features_in, output_dim);
    ReadoutModel model = load_readout_model_csv(readout_in);
    if (ds.feature_dim != model.feature_dim || ds.output_dim != model.output_dim) {
        throw std::runtime_error("feature file and readout model dimensions do not match");
    }
    std::filesystem::create_directories(out_dir);

    std::size_t correct = 0;
    std::vector<double> feature(static_cast<std::size_t>(ds.feature_dim));
    CsvWriter pred(out_dir / "feature_file_predictions.csv");
    pred.row({"index", "label", "predicted", "correct"});
    for (std::size_t n = 0; n < ds.num_samples(); ++n) {
        std::copy_n(&ds.X[n * static_cast<std::size_t>(ds.feature_dim)], ds.feature_dim, feature.begin());
        const int y = ds.y[n];
        const int p = predict_readout_class(feature, model, nullptr);
        const int ok = (p == y) ? 1 : 0;
        correct += static_cast<std::size_t>(ok);
        pred.values(n, y, p, ok);
    }
    const double acc = ds.num_samples() ? static_cast<double>(correct) / static_cast<double>(ds.num_samples()) : 0.0;
    CsvWriter summary(out_dir / "feature_file_eval_summary.csv");
    summary.row({"count", "correct", "accuracy", "feature_dim", "output_dim", "standardized"});
    summary.values(ds.num_samples(), correct, acc, ds.feature_dim, ds.output_dim, model.standardized ? 1 : 0);
    return {ds.num_samples(), correct, acc};
}

} // namespace thermo
