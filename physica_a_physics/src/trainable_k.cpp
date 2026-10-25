#include "trainable_k.hpp"

#include "csv_writer.hpp"
#include "feature_extractor.hpp"
#include "mnist_loader.hpp"
#include "readout_trainer.hpp"
#include "rng.hpp"
#include "thermo_network.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace thermo {

namespace {

inline double equilibrium_response(double h, const ThermoNetworkParams& p, double* dphi_dh) {
    // Solve 4*J4*x^3 + 2*J2*x - h = 0, the deterministic fixed point of
    // -2J2*x - 4J4*x^3 + h = 0. This is a differentiable surrogate for the
    // low-temperature reset-sampling feature used by the exact SDE backend.
    double x = h / std::max(2.0 * p.J2, 1.0e-12);
    if (p.J4 > 0.0) {
        const double mag = std::cbrt(std::abs(h) / (4.0 * p.J4 + 1.0e-12));
        x = (h >= 0.0 ? mag : -mag);
    }
    x = clip_value(x, p.use_clip, p.clip_x);
    for (int it = 0; it < 10; ++it) {
        const double f = 4.0 * p.J4 * x * x * x + 2.0 * p.J2 * x - h;
        const double df = 12.0 * p.J4 * x * x + 2.0 * p.J2;
        if (std::abs(df) < 1.0e-12) break;
        double xn = x - f / df;
        xn = clip_value(xn, p.use_clip, p.clip_x);
        if (std::abs(xn - x) < 1.0e-10) { x = xn; break; }
        x = xn;
    }
    const double denom = 2.0 * p.J2 + 12.0 * p.J4 * x * x;
    if (dphi_dh) *dphi_dh = (denom > 1.0e-12 ? 1.0 / denom : 0.0);
    return x;
}

std::vector<double> softmax(const std::vector<double>& scores) {
    const double m = *std::max_element(scores.begin(), scores.end());
    std::vector<double> p(scores.size(), 0.0);
    double s = 0.0;
    for (std::size_t i = 0; i < scores.size(); ++i) {
        p[i] = std::exp(scores[i] - m);
        s += p[i];
    }
    for (double& v : p) v /= std::max(s, 1.0e-300);
    return p;
}

void surrogate_forward(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    std::vector<double>& phi,
    std::vector<double>* dphi_dh) {

    const int N = p.num_neurons;
    const int D = p.input_dim;
    phi.assign(static_cast<std::size_t>(N), 0.0);
    if (dphi_dh) dphi_dh->assign(static_cast<std::size_t>(N), 0.0);
    for (int i = 0; i < N; ++i) {
        double h = w.b[static_cast<std::size_t>(i)];
        const std::size_t row = static_cast<std::size_t>(i) * static_cast<std::size_t>(D);
        for (int k = 0; k < D; ++k) h += w.K[row + static_cast<std::size_t>(k)] * image[static_cast<std::size_t>(k)];
        double grad = 0.0;
        const double x = equilibrium_response(h, p, &grad);
        phi[static_cast<std::size_t>(i)] = x;
        if (dphi_dh) (*dphi_dh)[static_cast<std::size_t>(i)] = grad;
    }
}

void compute_scores(const std::vector<double>& phi, const ReadoutModel& model, std::vector<double>& scores) {
    scores.assign(static_cast<std::size_t>(model.output_dim), 0.0);
    for (int c = 0; c < model.output_dim; ++c) {
        double s = model.gout[static_cast<std::size_t>(c)];
        const std::size_t row = static_cast<std::size_t>(c) * static_cast<std::size_t>(model.feature_dim);
        for (int i = 0; i < model.feature_dim; ++i) {
            s += model.Fout[row + static_cast<std::size_t>(i)] * phi[static_cast<std::size_t>(i)];
        }
        scores[static_cast<std::size_t>(c)] = s;
    }
}

double surrogate_loss_accuracy(
    const MnistDataset& ds,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    const ReadoutModel& model,
    double l2_k,
    double l2_f,
    double* acc_out) {

    std::vector<double> phi, scores;
    std::size_t correct = 0;
    double loss = 0.0;
    const std::size_t S = ds.images.size();
    for (std::size_t n = 0; n < S; ++n) {
        surrogate_forward(ds.images[n], p, w, phi, nullptr);
        compute_scores(phi, model, scores);
        auto prob = softmax(scores);
        const int y = static_cast<int>(ds.labels[n]);
        loss += -std::log(std::max(1.0e-300, prob[static_cast<std::size_t>(y)]));
        const int pred = static_cast<int>(std::distance(scores.begin(), std::max_element(scores.begin(), scores.end())));
        if (pred == y) ++correct;
    }
    loss /= static_cast<double>(std::max<std::size_t>(1, S));
    double rk = 0.0, rf = 0.0;
    for (double v : w.K) rk += v * v;
    for (double v : model.Fout) rf += v * v;
    loss += 0.5 * l2_k * rk + 0.5 * l2_f * rf;
    if (acc_out) *acc_out = S ? static_cast<double>(correct) / static_cast<double>(S) : 0.0;
    return loss;
}

} // namespace

TrainableKResult run_mnist_train_k_readout(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    const std::filesystem::path& readout_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const TrainableKConfig& cfg,
    int mpi_rank) {

    if (mpi_rank != 0) return {};
    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");
    if (ds.images.empty()) throw std::runtime_error("Empty MNIST dataset for trainable-K training");

    ThermoWeights w = weights_in.empty()
                       ? init_random_weights(p, cfg.seed + 7777ULL, sW, sK, sB, sF)
                       : load_thermo_weights_binary(weights_in);
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("Loaded weights shape does not match trainable-K network parameters");
    }
    if (cfg.zero_recurrent_w) std::fill(w.W.begin(), w.W.end(), 0.0);

    ReadoutModel model;
    model.feature_dim = p.num_neurons;
    model.output_dim = p.output_dim;
    model.standardized = false; // K changes during training; keep deployed readout in raw feature space.
    model.feature_mean.assign(static_cast<std::size_t>(p.num_neurons), 0.0);
    model.feature_std.assign(static_cast<std::size_t>(p.num_neurons), 1.0);
    model.Fout.assign(static_cast<std::size_t>(p.output_dim) * p.num_neurons, 0.0);
    model.gout.assign(static_cast<std::size_t>(p.output_dim), 0.0);

    GaussianRng rng(cfg.seed + 4242ULL);
    const double f_init = sF / std::sqrt(static_cast<double>(std::max(1, p.num_neurons)));
    for (double& v : model.Fout) v = f_init * rng.normal();

    std::vector<std::size_t> order(ds.images.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 shuf(splitmix64(cfg.seed + 9999ULL));

    std::filesystem::create_directories(out_dir);
    CsvWriter log(out_dir / "trainable_k_log.csv");
    log.row({"epoch", "loss", "accuracy", "k_lr", "f_lr", "l2_k", "l2_f", "batch_size"});

    const int N = p.num_neurons;
    const int D = p.input_dim;
    const int C = p.output_dim;
    std::vector<double> phi, dphi, scores, prob;
    std::vector<double> gK(static_cast<std::size_t>(N) * D, 0.0);
    std::vector<double> gb(static_cast<std::size_t>(N), 0.0);
    std::vector<double> gF(static_cast<std::size_t>(C) * N, 0.0);
    std::vector<double> gg(static_cast<std::size_t>(C), 0.0);
    std::vector<double> dphi_loss(static_cast<std::size_t>(N), 0.0);

    for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), shuf);
        for (std::size_t start = 0; start < order.size(); start += static_cast<std::size_t>(cfg.batch_size)) {
            const std::size_t end = std::min(order.size(), start + static_cast<std::size_t>(cfg.batch_size));
            const double invB = 1.0 / static_cast<double>(end - start);
            std::fill(gK.begin(), gK.end(), 0.0);
            std::fill(gb.begin(), gb.end(), 0.0);
            std::fill(gF.begin(), gF.end(), 0.0);
            std::fill(gg.begin(), gg.end(), 0.0);

            for (std::size_t pos = start; pos < end; ++pos) {
                const std::size_t n = order[pos];
                const auto& x = ds.images[n];
                surrogate_forward(x, p, w, phi, &dphi);
                compute_scores(phi, model, scores);
                prob = softmax(scores);
                prob[static_cast<std::size_t>(ds.labels[n])] -= 1.0;

                std::fill(dphi_loss.begin(), dphi_loss.end(), 0.0);
                for (int c = 0; c < C; ++c) {
                    const double ec = prob[static_cast<std::size_t>(c)] * invB;
                    gg[static_cast<std::size_t>(c)] += ec;
                    const std::size_t frow = static_cast<std::size_t>(c) * N;
                    for (int i = 0; i < N; ++i) {
                        gF[frow + static_cast<std::size_t>(i)] += ec * phi[static_cast<std::size_t>(i)];
                        dphi_loss[static_cast<std::size_t>(i)] += ec * model.Fout[frow + static_cast<std::size_t>(i)];
                    }
                }
                for (int i = 0; i < N; ++i) {
                    const double dh = dphi_loss[static_cast<std::size_t>(i)] * dphi[static_cast<std::size_t>(i)];
                    gb[static_cast<std::size_t>(i)] += dh;
                    const std::size_t krow = static_cast<std::size_t>(i) * D;
                    for (int k = 0; k < D; ++k) gK[krow + static_cast<std::size_t>(k)] += dh * x[static_cast<std::size_t>(k)];
                }
            }

            for (std::size_t i = 0; i < w.K.size(); ++i) w.K[i] -= cfg.k_lr * (gK[i] + cfg.l2_k * w.K[i]);
            if (cfg.train_bias) {
                for (std::size_t i = 0; i < w.b.size(); ++i) w.b[i] -= cfg.k_lr * gb[i];
            }
            for (std::size_t i = 0; i < model.Fout.size(); ++i) model.Fout[i] -= cfg.f_lr * (gF[i] + cfg.l2_f * model.Fout[i]);
            for (std::size_t c = 0; c < model.gout.size(); ++c) model.gout[c] -= cfg.f_lr * gg[c];
        }
        double acc = 0.0;
        const double loss = surrogate_loss_accuracy(ds, p, w, model, cfg.l2_k, cfg.l2_f, &acc);
        log.values(epoch, loss, acc, cfg.k_lr, cfg.f_lr, cfg.l2_k, cfg.l2_f, cfg.batch_size);
        if (epoch == 1 || epoch == cfg.epochs || epoch % 5 == 0) {
            std::cout << "trainable-K epoch " << epoch << "/" << cfg.epochs
                      << " surrogate_loss=" << loss << " surrogate_acc=" << acc << '\n';
        }
    }

    double acc = 0.0;
    const double loss = surrogate_loss_accuracy(ds, p, w, model, cfg.l2_k, cfg.l2_f, &acc);
    const auto wout = weights_out.empty() ? (out_dir / "thermo_weights_trainable_k.bin") : weights_out;
    const auto rout = readout_out.empty() ? (out_dir / "readout_weights.csv") : readout_out;
    save_thermo_weights_binary(wout, w);
    save_readout_model_csv(rout, model);

    CsvWriter summary(out_dir / "trainable_k_summary.csv");
    summary.row({"count", "num_neurons", "input_dim", "output_dim", "epochs", "batch_size", "k_lr", "f_lr", "l2_k", "l2_f", "surrogate_loss", "surrogate_accuracy", "weights_file", "readout_file"});
    summary.values(ds.images.size(), p.num_neurons, p.input_dim, p.output_dim, cfg.epochs, cfg.batch_size, cfg.k_lr, cfg.f_lr, cfg.l2_k, cfg.l2_f, loss, acc, wout.string(), rout.string());

    auto t1 = std::chrono::steady_clock::now();
    TrainableKResult res;
    res.count = ds.images.size();
    res.final_loss = loss;
    res.final_accuracy = acc;
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    return res;
}


namespace {

void surrogate_forward_energy(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    std::vector<double>& phi,
    std::vector<double>* dphi_dh) {

    const int N = p.num_neurons;
    const int D = p.input_dim;
    const int Dfeat = 3 * N;
    phi.assign(static_cast<std::size_t>(Dfeat), 0.0);
    if (dphi_dh) dphi_dh->assign(static_cast<std::size_t>(Dfeat), 0.0);

    for (int i = 0; i < N; ++i) {
        double h = w.b[static_cast<std::size_t>(i)];
        const std::size_t row = static_cast<std::size_t>(i) * static_cast<std::size_t>(D);
        for (int k = 0; k < D; ++k) {
            h += w.K[row + static_cast<std::size_t>(k)] * image[static_cast<std::size_t>(k)];
        }

        double dx_dh = 0.0;
        const double x = equilibrium_response(h, p, &dx_dh);
        const double x2 = x * x;
        const double x4 = x2 * x2;

        const std::size_t i0 = static_cast<std::size_t>(i);
        const std::size_t i1 = static_cast<std::size_t>(N + i);
        const std::size_t i2 = static_cast<std::size_t>(2 * N + i);
        phi[i0] = x;
        phi[i1] = x2;
        phi[i2] = x4;

        if (dphi_dh) {
            (*dphi_dh)[i0] = dx_dh;
            (*dphi_dh)[i1] = 2.0 * x * dx_dh;
            (*dphi_dh)[i2] = 4.0 * x * x * x * dx_dh;
        }
    }
}

double surrogate_loss_accuracy_energy(
    const MnistDataset& ds,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    const ReadoutModel& model,
    double l2_k,
    double l2_f,
    double* acc_out) {

    std::vector<double> phi, scores;
    std::size_t correct = 0;
    double loss = 0.0;
    const std::size_t S = ds.images.size();
    for (std::size_t n = 0; n < S; ++n) {
        surrogate_forward_energy(ds.images[n], p, w, phi, nullptr);
        compute_scores(phi, model, scores);
        auto prob = softmax(scores);
        const int y = static_cast<int>(ds.labels[n]);
        loss += -std::log(std::max(1.0e-300, prob[static_cast<std::size_t>(y)]));
        const int pred = static_cast<int>(std::distance(scores.begin(), std::max_element(scores.begin(), scores.end())));
        if (pred == y) ++correct;
    }
    loss /= static_cast<double>(std::max<std::size_t>(1, S));
    double rk = 0.0, rf = 0.0;
    for (double v : w.K) rk += v * v;
    for (double v : model.Fout) rf += v * v;
    loss += 0.5 * l2_k * rk + 0.5 * l2_f * rf;
    if (acc_out) *acc_out = S ? static_cast<double>(correct) / static_cast<double>(S) : 0.0;
    return loss;
}

} // namespace

TrainableKResult run_mnist_train_k_readout_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    const std::filesystem::path& readout_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const TrainableKConfig& cfg,
    int mpi_rank) {

    if (mpi_rank != 0) return {};
    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");
    if (ds.images.empty()) throw std::runtime_error("Empty MNIST dataset for energy-aware trainable-K training");

    ThermoWeights w = weights_in.empty()
                       ? init_random_weights(p, cfg.seed + 7777ULL, sW, sK, sB, sF)
                       : load_thermo_weights_binary(weights_in);
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("Loaded weights shape does not match trainable-K network parameters");
    }
    if (cfg.zero_recurrent_w) std::fill(w.W.begin(), w.W.end(), 0.0);

    const int N = p.num_neurons;
    const int D = p.input_dim;
    const int C = p.output_dim;
    const int Dfeat = 3 * N;

    ReadoutModel model;
    model.feature_dim = Dfeat;
    model.output_dim = C;
    // K changes during training, so deployment readout is only a surrogate helper.
    // The real workflow is: save the trained K, extract true SDE v8 energy features,
    // then train a standardized readout using mnist-train-readout.
    model.standardized = false;
    model.feature_mean.assign(static_cast<std::size_t>(Dfeat), 0.0);
    model.feature_std.assign(static_cast<std::size_t>(Dfeat), 1.0);
    model.Fout.assign(static_cast<std::size_t>(C) * static_cast<std::size_t>(Dfeat), 0.0);
    model.gout.assign(static_cast<std::size_t>(C), 0.0);

    GaussianRng rng(cfg.seed + 4242ULL);
    const double f_init = sF / std::sqrt(static_cast<double>(std::max(1, Dfeat)));
    for (double& v : model.Fout) v = f_init * rng.normal();

    std::vector<std::size_t> order(ds.images.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 shuf(splitmix64(cfg.seed + 9999ULL));

    std::filesystem::create_directories(out_dir);
    CsvWriter log(out_dir / "trainable_k_energy_log.csv");
    log.row({"epoch", "loss", "accuracy", "k_lr", "f_lr", "l2_k", "l2_f", "batch_size", "feature_dim", "feature_type"});

    std::vector<double> phi, dphi_dh, scores, prob;
    std::vector<double> gK(static_cast<std::size_t>(N) * static_cast<std::size_t>(D), 0.0);
    std::vector<double> gb(static_cast<std::size_t>(N), 0.0);
    std::vector<double> gF(static_cast<std::size_t>(C) * static_cast<std::size_t>(Dfeat), 0.0);
    std::vector<double> gg(static_cast<std::size_t>(C), 0.0);
    std::vector<double> dphi_loss(static_cast<std::size_t>(Dfeat), 0.0);

    for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), shuf);
        for (std::size_t start = 0; start < order.size(); start += static_cast<std::size_t>(cfg.batch_size)) {
            const std::size_t end = std::min(order.size(), start + static_cast<std::size_t>(cfg.batch_size));
            const double invB = 1.0 / static_cast<double>(end - start);
            std::fill(gK.begin(), gK.end(), 0.0);
            std::fill(gb.begin(), gb.end(), 0.0);
            std::fill(gF.begin(), gF.end(), 0.0);
            std::fill(gg.begin(), gg.end(), 0.0);

            for (std::size_t pos = start; pos < end; ++pos) {
                const std::size_t n = order[pos];
                const auto& x_img = ds.images[n];
                surrogate_forward_energy(x_img, p, w, phi, &dphi_dh);
                compute_scores(phi, model, scores);
                prob = softmax(scores);
                prob[static_cast<std::size_t>(ds.labels[n])] -= 1.0;

                std::fill(dphi_loss.begin(), dphi_loss.end(), 0.0);
                for (int c = 0; c < C; ++c) {
                    const double ec = prob[static_cast<std::size_t>(c)] * invB;
                    gg[static_cast<std::size_t>(c)] += ec;
                    const std::size_t frow = static_cast<std::size_t>(c) * static_cast<std::size_t>(Dfeat);
                    for (int q = 0; q < Dfeat; ++q) {
                        gF[frow + static_cast<std::size_t>(q)] += ec * phi[static_cast<std::size_t>(q)];
                        dphi_loss[static_cast<std::size_t>(q)] += ec * model.Fout[frow + static_cast<std::size_t>(q)];
                    }
                }

                for (int i = 0; i < N; ++i) {
                    const std::size_t i0 = static_cast<std::size_t>(i);
                    const std::size_t i1 = static_cast<std::size_t>(N + i);
                    const std::size_t i2 = static_cast<std::size_t>(2 * N + i);
                    const double dh = dphi_loss[i0] * dphi_dh[i0]
                                    + dphi_loss[i1] * dphi_dh[i1]
                                    + dphi_loss[i2] * dphi_dh[i2];
                    gb[static_cast<std::size_t>(i)] += dh;
                    const std::size_t krow = static_cast<std::size_t>(i) * static_cast<std::size_t>(D);
                    for (int k = 0; k < D; ++k) {
                        gK[krow + static_cast<std::size_t>(k)] += dh * x_img[static_cast<std::size_t>(k)];
                    }
                }
            }

            for (std::size_t i = 0; i < w.K.size(); ++i) w.K[i] -= cfg.k_lr * (gK[i] + cfg.l2_k * w.K[i]);
            if (cfg.train_bias) {
                for (std::size_t i = 0; i < w.b.size(); ++i) w.b[i] -= cfg.k_lr * gb[i];
            }
            for (std::size_t i = 0; i < model.Fout.size(); ++i) model.Fout[i] -= cfg.f_lr * (gF[i] + cfg.l2_f * model.Fout[i]);
            for (std::size_t c = 0; c < model.gout.size(); ++c) model.gout[c] -= cfg.f_lr * gg[c];
        }

        double acc = 0.0;
        const double loss = surrogate_loss_accuracy_energy(ds, p, w, model, cfg.l2_k, cfg.l2_f, &acc);
        log.values(epoch, loss, acc, cfg.k_lr, cfg.f_lr, cfg.l2_k, cfg.l2_f, cfg.batch_size, Dfeat, "ex1_ex2_ex4_surrogate");
        if (epoch == 1 || epoch == cfg.epochs || epoch % 5 == 0) {
            std::cout << "energy-aware trainable-K epoch " << epoch << "/" << cfg.epochs
                      << " surrogate_loss=" << loss << " surrogate_acc=" << acc << '\n';
        }
    }

    double acc = 0.0;
    const double loss = surrogate_loss_accuracy_energy(ds, p, w, model, cfg.l2_k, cfg.l2_f, &acc);
    const auto wout = weights_out.empty() ? (out_dir / "thermo_weights_energy_trainable_k.bin") : weights_out;
    const auto rout = readout_out.empty() ? (out_dir / "energy_surrogate_readout_weights.csv") : readout_out;
    save_thermo_weights_binary(wout, w);
    save_readout_model_csv(rout, model);

    CsvWriter summary(out_dir / "trainable_k_energy_summary.csv");
    summary.row({"count", "num_neurons", "input_dim", "output_dim", "feature_dim", "epochs", "batch_size", "k_lr", "f_lr", "l2_k", "l2_f", "surrogate_loss", "surrogate_accuracy", "weights_file", "surrogate_readout_file", "feature_type", "note"});
    summary.values(ds.images.size(), p.num_neurons, p.input_dim, p.output_dim, Dfeat, cfg.epochs, cfg.batch_size, cfg.k_lr, cfg.f_lr, cfg.l2_k, cfg.l2_f, loss, acc, wout.string(), rout.string(), "ex1_ex2_ex4_surrogate", "After this step, extract real SDE energy features and train a fresh standardized readout.");

    auto t1 = std::chrono::steady_clock::now();
    TrainableKResult res;
    res.count = ds.images.size();
    res.final_loss = loss;
    res.final_accuracy = acc;
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    return res;
}

TrainableKResult run_csv_train_k_readout_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& csv_input,
    const std::filesystem::path& csv_labels,
    std::size_t max_samples,
    double csv_scale,
    const ThermoNetworkParams& p,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    const std::filesystem::path& readout_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const TrainableKConfig& cfg,
    int mpi_rank) {

    if (mpi_rank != 0) return {};
    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_csv_dataset(csv_input, csv_labels, max_samples, csv_scale);
    if (ds.images.empty()) throw std::runtime_error("Empty CSV dataset for energy-aware trainable-K training");
    if (p.input_dim != static_cast<int>(ds.images[0].size())) {
        throw std::runtime_error("network input_dim must match CSV feature dimension");
    }

    ThermoWeights w = weights_in.empty()
                       ? init_random_weights(p, cfg.seed + 7777ULL, sW, sK, sB, sF)
                       : load_thermo_weights_binary(weights_in);
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("Loaded weights shape does not match trainable-K network parameters");
    }
    if (cfg.zero_recurrent_w) std::fill(w.W.begin(), w.W.end(), 0.0);

    const int N = p.num_neurons;
    const int D = p.input_dim;
    const int C = p.output_dim;
    const int Dfeat = 3 * N;

    ReadoutModel model;
    model.feature_dim = Dfeat;
    model.output_dim = C;
    model.standardized = false;
    model.feature_mean.assign(static_cast<std::size_t>(Dfeat), 0.0);
    model.feature_std.assign(static_cast<std::size_t>(Dfeat), 1.0);
    model.Fout.assign(static_cast<std::size_t>(C) * static_cast<std::size_t>(Dfeat), 0.0);
    model.gout.assign(static_cast<std::size_t>(C), 0.0);

    GaussianRng rng(cfg.seed + 4242ULL);
    const double f_init = sF / std::sqrt(static_cast<double>(std::max(1, Dfeat)));
    for (double& v : model.Fout) v = f_init * rng.normal();

    std::vector<std::size_t> order(ds.images.size());
    std::iota(order.begin(), order.end(), 0);
    std::mt19937_64 shuf(splitmix64(cfg.seed + 9999ULL));

    std::filesystem::create_directories(out_dir);
    CsvWriter log(out_dir / "trainable_k_energy_log.csv");
    log.row({"epoch", "loss", "accuracy", "k_lr", "f_lr", "l2_k", "l2_f", "batch_size", "feature_dim", "feature_type", "data_format"});

    std::vector<double> phi, dphi_dh, scores, prob;
    std::vector<double> gK(static_cast<std::size_t>(N) * static_cast<std::size_t>(D), 0.0);
    std::vector<double> gb(static_cast<std::size_t>(N), 0.0);
    std::vector<double> gF(static_cast<std::size_t>(C) * static_cast<std::size_t>(Dfeat), 0.0);
    std::vector<double> gg(static_cast<std::size_t>(C), 0.0);
    std::vector<double> dphi_loss(static_cast<std::size_t>(Dfeat), 0.0);

    for (int epoch = 1; epoch <= cfg.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), shuf);
        for (std::size_t start = 0; start < order.size(); start += static_cast<std::size_t>(cfg.batch_size)) {
            const std::size_t end = std::min(order.size(), start + static_cast<std::size_t>(cfg.batch_size));
            const double invB = 1.0 / static_cast<double>(end - start);
            std::fill(gK.begin(), gK.end(), 0.0);
            std::fill(gb.begin(), gb.end(), 0.0);
            std::fill(gF.begin(), gF.end(), 0.0);
            std::fill(gg.begin(), gg.end(), 0.0);

            for (std::size_t pos = start; pos < end; ++pos) {
                const std::size_t n = order[pos];
                const auto& x_img = ds.images[n];
                surrogate_forward_energy(x_img, p, w, phi, &dphi_dh);
                compute_scores(phi, model, scores);
                prob = softmax(scores);
                prob[static_cast<std::size_t>(ds.labels[n])] -= 1.0;

                std::fill(dphi_loss.begin(), dphi_loss.end(), 0.0);
                for (int c = 0; c < C; ++c) {
                    const double ec = prob[static_cast<std::size_t>(c)] * invB;
                    gg[static_cast<std::size_t>(c)] += ec;
                    const std::size_t frow = static_cast<std::size_t>(c) * static_cast<std::size_t>(Dfeat);
                    for (int q = 0; q < Dfeat; ++q) {
                        gF[frow + static_cast<std::size_t>(q)] += ec * phi[static_cast<std::size_t>(q)];
                        dphi_loss[static_cast<std::size_t>(q)] += ec * model.Fout[frow + static_cast<std::size_t>(q)];
                    }
                }

                for (int i = 0; i < N; ++i) {
                    const std::size_t i0 = static_cast<std::size_t>(i);
                    const std::size_t i1 = static_cast<std::size_t>(N + i);
                    const std::size_t i2 = static_cast<std::size_t>(2 * N + i);
                    const double dh = dphi_loss[i0] * dphi_dh[i0]
                                    + dphi_loss[i1] * dphi_dh[i1]
                                    + dphi_loss[i2] * dphi_dh[i2];
                    gb[static_cast<std::size_t>(i)] += dh;
                    const std::size_t krow = static_cast<std::size_t>(i) * static_cast<std::size_t>(D);
                    for (int k = 0; k < D; ++k) {
                        gK[krow + static_cast<std::size_t>(k)] += dh * x_img[static_cast<std::size_t>(k)];
                    }
                }
            }

            for (std::size_t i = 0; i < w.K.size(); ++i) w.K[i] -= cfg.k_lr * (gK[i] + cfg.l2_k * w.K[i]);
            if (cfg.train_bias) {
                for (std::size_t i = 0; i < w.b.size(); ++i) w.b[i] -= cfg.k_lr * gb[i];
            }
            for (std::size_t i = 0; i < model.Fout.size(); ++i) model.Fout[i] -= cfg.f_lr * (gF[i] + cfg.l2_f * model.Fout[i]);
            for (std::size_t c = 0; c < model.gout.size(); ++c) model.gout[c] -= cfg.f_lr * gg[c];
        }

        double acc = 0.0;
        const double loss = surrogate_loss_accuracy_energy(ds, p, w, model, cfg.l2_k, cfg.l2_f, &acc);
        log.values(epoch, loss, acc, cfg.k_lr, cfg.f_lr, cfg.l2_k, cfg.l2_f, cfg.batch_size, Dfeat, "ex1_ex2_ex4_surrogate", "csv");
        if (epoch == 1 || epoch == cfg.epochs || epoch % 5 == 0) {
            std::cout << "CSV energy-aware trainable-K epoch " << epoch << "/" << cfg.epochs
                      << " surrogate_loss=" << loss << " surrogate_acc=" << acc << '\n';
        }
    }

    double acc = 0.0;
    const double loss = surrogate_loss_accuracy_energy(ds, p, w, model, cfg.l2_k, cfg.l2_f, &acc);
    const auto wout = weights_out.empty() ? (out_dir / "thermo_weights_energy_trainable_k.bin") : weights_out;
    const auto rout = readout_out.empty() ? (out_dir / "energy_surrogate_readout_weights.csv") : readout_out;
    save_thermo_weights_binary(wout, w);
    save_readout_model_csv(rout, model);

    CsvWriter summary(out_dir / "trainable_k_energy_summary.csv");
    summary.row({"count", "num_neurons", "input_dim", "output_dim", "feature_dim", "epochs", "batch_size", "k_lr", "f_lr", "l2_k", "l2_f", "surrogate_loss", "surrogate_accuracy", "weights_file", "surrogate_readout_file", "feature_type", "data_format", "csv_input", "note"});
    summary.values(ds.images.size(), p.num_neurons, p.input_dim, p.output_dim, Dfeat, cfg.epochs, cfg.batch_size, cfg.k_lr, cfg.f_lr, cfg.l2_k, cfg.l2_f, loss, acc, wout.string(), rout.string(), "ex1_ex2_ex4_surrogate", "csv", csv_input.string(), "After this step, extract true SDE energy features and train a fresh standardized readout.");

    auto t1 = std::chrono::steady_clock::now();
    TrainableKResult res;
    res.count = ds.images.size();
    res.final_loss = loss;
    res.final_accuracy = acc;
    res.elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    return res;
}

} // namespace thermo
