#include "feature_extractor.hpp"
#include "thermo_cuda.hpp"
#include "csv_writer.hpp"
#include "mnist_loader.hpp"
#include "thermo_network.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

#if THERMO_USE_MPI
#include <mpi.h>
#endif

namespace thermo {

namespace {

template <typename T>
void write_binary(std::ofstream& out, const T& v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(T));
    if (!out) throw std::runtime_error("Binary write failed");
}

template <typename T>
void read_binary(std::ifstream& in, T& v) {
    in.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!in) throw std::runtime_error("Binary read failed");
}

void write_double_vector(std::ofstream& out, const std::vector<double>& v) {
    const std::uint64_t n = static_cast<std::uint64_t>(v.size());
    write_binary(out, n);
    if (n) out.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(n * sizeof(double)));
    if (!out) throw std::runtime_error("Binary vector write failed");
}

void read_double_vector(std::ifstream& in, std::vector<double>& v) {
    std::uint64_t n = 0;
    read_binary(in, n);
    v.assign(static_cast<std::size_t>(n), 0.0);
    if (n) in.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(double)));
    if (!in) throw std::runtime_error("Binary vector read failed");
}

void reduce_sum_double_vector_to_root(std::vector<double>& v, int mpi_rank, int mpi_size) {
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        std::vector<double> tmp;
        if (mpi_rank == 0) tmp.assign(v.size(), 0.0);
        MPI_Reduce(v.data(), mpi_rank == 0 ? tmp.data() : nullptr, static_cast<int>(v.size()), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (mpi_rank == 0) v.swap(tmp);
    }
#else
    (void)mpi_rank; (void)mpi_size;
#endif
}

void reduce_sum_int_vector_to_root(std::vector<int>& v, int mpi_rank, int mpi_size) {
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        std::vector<int> tmp;
        if (mpi_rank == 0) tmp.assign(v.size(), 0);
        MPI_Reduce(v.data(), mpi_rank == 0 ? tmp.data() : nullptr, static_cast<int>(v.size()), MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        if (mpi_rank == 0) v.swap(tmp);
    }
#else
    (void)mpi_rank; (void)mpi_size;
#endif
}

ThermoWeights load_or_create_weights(
    const ThermoNetworkParams& p,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    double sW,
    double sK,
    double sB,
    double sF) {
    if (!weights_in.empty()) return load_thermo_weights_binary(weights_in);
    return init_random_weights(p, seed + 7777ULL, sW, sK, sB, sF);
}

void check_weight_shape(const ThermoNetworkParams& p, const ThermoWeights& w) {
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("Loaded thermodynamic weights shape does not match current network parameters");
    }
}

} // namespace

void save_thermo_weights_binary(const std::filesystem::path& path, const ThermoWeights& w) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("Cannot open weights for writing: " + path.string());
    const char magic[16] = {'T','H','E','R','M','O','_','W','G','T','_','V','1','\0','\0','\0'};
    out.write(magic, sizeof(magic));
    const std::int64_t N = w.num_neurons;
    const std::int64_t D = w.input_dim;
    const std::int64_t C = w.output_dim;
    write_binary(out, N);
    write_binary(out, D);
    write_binary(out, C);
    write_double_vector(out, w.W);
    write_double_vector(out, w.K);
    write_double_vector(out, w.b);
    write_double_vector(out, w.Fout);
    write_double_vector(out, w.gout);
}

ThermoWeights load_thermo_weights_binary(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open weights for reading: " + path.string());
    char magic[16] = {};
    in.read(magic, sizeof(magic));
    const char expected[16] = {'T','H','E','R','M','O','_','W','G','T','_','V','1','\0','\0','\0'};
    if (std::memcmp(magic, expected, sizeof(magic)) != 0) throw std::runtime_error("Invalid thermo weights file magic: " + path.string());
    std::int64_t N = 0, D = 0, C = 0;
    read_binary(in, N);
    read_binary(in, D);
    read_binary(in, C);
    ThermoWeights w;
    w.num_neurons = static_cast<int>(N);
    w.input_dim = static_cast<int>(D);
    w.output_dim = static_cast<int>(C);
    read_double_vector(in, w.W);
    read_double_vector(in, w.K);
    read_double_vector(in, w.b);
    read_double_vector(in, w.Fout);
    read_double_vector(in, w.gout);
    if (w.W.size() != static_cast<std::size_t>(w.num_neurons) * w.num_neurons) throw std::runtime_error("Bad W size in weights file");
    if (w.K.size() != static_cast<std::size_t>(w.num_neurons) * w.input_dim) throw std::runtime_error("Bad K size in weights file");
    if (w.b.size() != static_cast<std::size_t>(w.num_neurons)) throw std::runtime_error("Bad b size in weights file");
    if (w.Fout.size() != static_cast<std::size_t>(w.output_dim) * w.num_neurons) throw std::runtime_error("Bad Fout size in weights file");
    if (w.gout.size() != static_cast<std::size_t>(w.output_dim)) throw std::runtime_error("Bad gout size in weights file");
    return w;
}

FeatureExtractResult run_mnist_extract_features(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");

    ThermoWeights weights = load_or_create_weights(p, seed, weights_in, sW, sK, sB, sF);
    check_weight_shape(p, weights);

    if (backend == "cuda") {
        thermo_cuda_set_device_for_rank(mpi_rank);
    } else if (backend != "cpu") {
        throw std::runtime_error("Unknown --backend: " + backend);
    }

    const std::size_t S = ds.images.size();
    const int D = p.num_neurons;
    std::vector<double> features(S * static_cast<std::size_t>(D), 0.0);
    std::vector<int> flags(S, 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < S; idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> mean_x;
        if (backend == "cuda") {
            simulate_image_reset_sampling_cuda(ds.images[idx], p, weights, M, seed + 100000ULL + idx, mean_x);
        } else {
            simulate_image_reset_sampling(ds.images[idx], p, weights, M, seed + 100000ULL + idx, mean_x);
        }
        std::copy(mean_x.begin(), mean_x.end(), features.begin() + static_cast<std::ptrdiff_t>(idx * static_cast<std::size_t>(D)));
        flags[idx] = 1;
    }

    reduce_sum_double_vector_to_root(features, mpi_rank, mpi_size);
    reduce_sum_int_vector_to_root(flags, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        for (std::size_t i = 0; i < S; ++i) {
            if (flags[i] != 1) throw std::runtime_error("MPI feature extraction did not fill every sample exactly once");
        }
        const auto actual_weights_out = weights_out.empty() ? (out_dir / "thermo_weights.bin") : weights_out;
        if (weights_in.empty()) save_thermo_weights_binary(actual_weights_out, weights);

        // Dynamic-width rows are easier to write with a direct stream.
        std::ofstream out(out_dir / "features.csv");
        if (!out) throw std::runtime_error("Cannot open features.csv for writing");
        out << std::setprecision(17);
        out << "index,label";
        for (int d = 0; d < D; ++d) out << ",f" << d;
        out << '\n';
        for (std::size_t i = 0; i < S; ++i) {
            out << i << ',' << static_cast<int>(ds.labels[i]);
            const std::size_t row = i * static_cast<std::size_t>(D);
            for (int d = 0; d < D; ++d) out << ',' << features[row + static_cast<std::size_t>(d)];
            out << '\n';
        }

        CsvWriter summary(out_dir / "feature_extract_summary.csv");
        summary.row({"count", "feature_dim", "M", "num_neurons", "input_dim", "output_dim", "J2", "J4", "mu", "kBT", "dt", "tf", "Nt", "sW", "sK", "sB", "sF", "elapsed_sec", "weights_file", "backend"});
        summary.values(S, D, M, p.num_neurons, p.input_dim, p.output_dim, p.J2, p.J4, p.mu, p.kBT, p.dt, p.tf, p.nt(), sW, sK, sB, sF, elapsed, actual_weights_out.string(), backend);
    }

    FeatureExtractResult res;
    res.count = S;
    res.elapsed_sec = elapsed;
    return res;
}


FeatureRepeatabilityResult run_mnist_feature_repeatability(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    int repeats,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    if (repeats < 2) throw std::runtime_error("--repeats must be at least 2 for feature repeatability");
    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");

    ThermoWeights weights = load_or_create_weights(p, seed, weights_in, sW, sK, sB, sF);
    check_weight_shape(p, weights);

    if (backend == "cuda") {
        thermo_cuda_set_device_for_rank(mpi_rank);
    } else if (backend != "cpu") {
        throw std::runtime_error("Unknown --backend: " + backend);
    }

    const std::size_t S = ds.images.size();
    const int D = p.num_neurons;
    std::vector<double> mean_features(S * static_cast<std::size_t>(D), 0.0);
    std::vector<double> within_mse(S, 0.0);
    std::vector<double> mean_norm(S, 0.0);
    std::vector<int> flags(S, 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < S; idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> sum(static_cast<std::size_t>(D), 0.0);
        std::vector<double> sumsq(static_cast<std::size_t>(D), 0.0);
        for (int r = 0; r < repeats; ++r) {
            std::vector<double> phi;
            const std::uint64_t rep_seed = seed + 300000ULL + idx * 1009ULL + static_cast<std::uint64_t>(r) * 9176ULL;
            if (backend == "cuda") {
                simulate_image_reset_sampling_cuda(ds.images[idx], p, weights, M, rep_seed, phi);
            } else {
                simulate_image_reset_sampling(ds.images[idx], p, weights, M, rep_seed, phi);
            }
            for (int d = 0; d < D; ++d) {
                const double v = phi[static_cast<std::size_t>(d)];
                sum[static_cast<std::size_t>(d)] += v;
                sumsq[static_cast<std::size_t>(d)] += v * v;
            }
        }
        double wmse = 0.0;
        double norm2 = 0.0;
        const std::size_t row = idx * static_cast<std::size_t>(D);
        for (int d = 0; d < D; ++d) {
            const double mu = sum[static_cast<std::size_t>(d)] / static_cast<double>(repeats);
            const double ex2 = sumsq[static_cast<std::size_t>(d)] / static_cast<double>(repeats);
            const double var = std::max(0.0, ex2 - mu * mu);
            mean_features[row + static_cast<std::size_t>(d)] = mu;
            wmse += var;
            norm2 += mu * mu;
        }
        within_mse[idx] = wmse / static_cast<double>(D);
        mean_norm[idx] = std::sqrt(norm2 / static_cast<double>(D));
        flags[idx] = 1;
    }

    reduce_sum_double_vector_to_root(mean_features, mpi_rank, mpi_size);
    reduce_sum_double_vector_to_root(within_mse, mpi_rank, mpi_size);
    reduce_sum_double_vector_to_root(mean_norm, mpi_rank, mpi_size);
    reduce_sum_int_vector_to_root(flags, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    FeatureRepeatabilityResult res;
    res.count = S;
    res.repeats = repeats;
    res.elapsed_sec = elapsed;

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        for (std::size_t i = 0; i < S; ++i) {
            if (flags[i] != 1) throw std::runtime_error("MPI repeatability did not fill every sample exactly once");
        }
        const auto actual_weights_out = weights_out.empty() ? (out_dir / "thermo_weights.bin") : weights_out;
        if (weights_in.empty()) save_thermo_weights_binary(actual_weights_out, weights);

        std::vector<double> global_mean(static_cast<std::size_t>(D), 0.0);
        for (std::size_t i = 0; i < S; ++i) {
            const std::size_t row = i * static_cast<std::size_t>(D);
            for (int d = 0; d < D; ++d) global_mean[static_cast<std::size_t>(d)] += mean_features[row + static_cast<std::size_t>(d)];
        }
        for (double& v : global_mean) v /= static_cast<double>(S);

        double avg_within = 0.0;
        double between = 0.0;
        for (std::size_t i = 0; i < S; ++i) {
            avg_within += within_mse[i];
            const std::size_t row = i * static_cast<std::size_t>(D);
            double dist2 = 0.0;
            for (int d = 0; d < D; ++d) {
                const double diff = mean_features[row + static_cast<std::size_t>(d)] - global_mean[static_cast<std::size_t>(d)];
                dist2 += diff * diff;
            }
            between += dist2 / static_cast<double>(D);
        }
        avg_within /= static_cast<double>(S);
        between /= static_cast<double>(S);
        const double snr = between / (avg_within + 1.0e-15);

        CsvWriter detail(out_dir / "feature_repeatability.csv");
        detail.row({"index", "label", "within_mse", "mean_feature_rms"});
        for (std::size_t i = 0; i < S; ++i) {
            detail.values(i, static_cast<int>(ds.labels[i]), within_mse[i], mean_norm[i]);
        }

        CsvWriter summary(out_dir / "feature_repeatability_summary.csv");
        summary.row({"count", "feature_dim", "M", "repeats", "mean_within_mse", "between_image_mse", "signal_to_noise", "num_neurons", "input_dim", "output_dim", "J2", "J4", "mu", "kBT", "dt", "tf", "Nt", "sW", "sK", "sB", "sF", "elapsed_sec", "weights_file", "backend"});
        summary.values(S, D, M, repeats, avg_within, between, snr, p.num_neurons, p.input_dim, p.output_dim, p.J2, p.J4, p.mu, p.kBT, p.dt, p.tf, p.nt(), sW, sK, sB, sF, elapsed, actual_weights_out.string(), backend);

        res.mean_within_mse = avg_within;
        res.between_image_mse = between;
        res.signal_to_noise = snr;
    }
    return res;
}

EvalReadoutResult run_mnist_eval_readout(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& readout_in,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    if (weights_in.empty()) throw std::runtime_error("--weights-in is required for mnist-eval-readout");
    if (readout_in.empty()) throw std::runtime_error("--readout-in is required for mnist-eval-readout");

    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");
    ThermoWeights weights = load_thermo_weights_binary(weights_in);
    check_weight_shape(p, weights);
    ReadoutModel readout = load_readout_model_csv(readout_in);
    if (readout.feature_dim != p.num_neurons || readout.output_dim != p.output_dim) {
        throw std::runtime_error("readout model shape does not match network output feature dimension");
    }

    if (backend == "cuda") {
        thermo_cuda_set_device_for_rank(mpi_rank);
    } else if (backend != "cpu") {
        throw std::runtime_error("Unknown --backend: " + backend);
    }

    std::size_t local_count = 0;
    std::size_t local_correct = 0;
    std::vector<int> pred_vec(ds.images.size(), 0);
    std::vector<int> pred_flag(ds.images.size(), 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < ds.images.size(); idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> mean_x;
        if (backend == "cuda") {
            simulate_image_reset_sampling_cuda(ds.images[idx], p, weights, M, seed + 200000ULL + idx, mean_x);
        } else {
            simulate_image_reset_sampling(ds.images[idx], p, weights, M, seed + 200000ULL + idx, mean_x);
        }
        const int pred = predict_readout_class(mean_x, readout, nullptr);
        pred_vec[idx] = pred;
        pred_flag[idx] = 1;
        if (pred == static_cast<int>(ds.labels[idx])) ++local_correct;
        ++local_count;
    }

    std::size_t global_count = local_count;
    std::size_t global_correct = local_correct;
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        unsigned long long lc = static_cast<unsigned long long>(local_count), gc = 0;
        unsigned long long lcor = static_cast<unsigned long long>(local_correct), gcor = 0;
        MPI_Reduce(&lc, &gc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&lcor, &gcor, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        global_count = static_cast<std::size_t>(gc);
        global_correct = static_cast<std::size_t>(gcor);
    }
#endif
    reduce_sum_int_vector_to_root(pred_vec, mpi_rank, mpi_size);
    reduce_sum_int_vector_to_root(pred_flag, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        const double acc = global_count ? static_cast<double>(global_correct) / static_cast<double>(global_count) : 0.0;
        CsvWriter summary(out_dir / "mnist_eval_readout_summary.csv");
        summary.row({"count", "correct", "accuracy", "elapsed_sec", "M", "num_neurons", "input_dim", "output_dim", "dt", "tf", "Nt", "backend"});
        summary.values(global_count, global_correct, acc, elapsed, M, p.num_neurons, p.input_dim, p.output_dim, p.dt, p.tf, p.nt(), backend);

        CsvWriter pred_csv(out_dir / "mnist_predictions.csv");
        pred_csv.row({"index", "label", "predicted", "correct"});
        for (std::size_t i = 0; i < ds.images.size(); ++i) {
            if (pred_flag[i] != 1) throw std::runtime_error("MPI evaluation did not fill every prediction exactly once");
            const int label = static_cast<int>(ds.labels[i]);
            pred_csv.values(i, label, pred_vec[i], pred_vec[i] == label ? 1 : 0);
        }
    }

    EvalReadoutResult res;
    res.count = global_count;
    res.correct = global_correct;
    res.accuracy = global_count ? static_cast<double>(global_correct) / static_cast<double>(global_count) : 0.0;
    res.elapsed_sec = elapsed;
    return res;
}


FeatureExtractResult run_mnist_extract_features_moments(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");

    ThermoWeights weights = load_or_create_weights(p, seed, weights_in, sW, sK, sB, sF);
    check_weight_shape(p, weights);

    if (backend == "cuda") {
        thermo_cuda_set_device_for_rank(mpi_rank);
    } else if (backend != "cpu") {
        throw std::runtime_error("Unknown --backend: " + backend);
    }

    const std::size_t S = ds.images.size();
    const int N = p.num_neurons;
    const int Dfeat = 2 * N;
    std::vector<double> features(S * static_cast<std::size_t>(Dfeat), 0.0);
    std::vector<int> flags(S, 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < S; idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> mean_x;
        std::vector<double> var_x;
        if (backend == "cuda") {
            simulate_image_reset_sampling_moments_cuda(ds.images[idx], p, weights, M, seed + 300000ULL + idx, mean_x, var_x);
        } else {
            simulate_image_reset_sampling_moments(ds.images[idx], p, weights, M, seed + 300000ULL + idx, mean_x, var_x);
        }
        const std::size_t row = idx * static_cast<std::size_t>(Dfeat);
        for (int d = 0; d < N; ++d) {
            features[row + static_cast<std::size_t>(d)] = mean_x[static_cast<std::size_t>(d)];
            features[row + static_cast<std::size_t>(N + d)] = var_x[static_cast<std::size_t>(d)];
        }
        flags[idx] = 1;
    }

    reduce_sum_double_vector_to_root(features, mpi_rank, mpi_size);
    reduce_sum_int_vector_to_root(flags, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        for (std::size_t i = 0; i < S; ++i) {
            if (flags[i] != 1) throw std::runtime_error("MPI moments feature extraction did not fill every sample exactly once");
        }
        const auto actual_weights_out = weights_out.empty() ? (out_dir / "thermo_weights.bin") : weights_out;
        if (weights_in.empty()) save_thermo_weights_binary(actual_weights_out, weights);

        std::ofstream out(out_dir / "features.csv");
        if (!out) throw std::runtime_error("Cannot open features.csv for writing");
        out << std::setprecision(17);
        out << "index,label";
        for (int d = 0; d < N; ++d) out << ",mean" << d;
        for (int d = 0; d < N; ++d) out << ",var" << d;
        out << '\n';
        for (std::size_t i = 0; i < S; ++i) {
            out << i << ',' << static_cast<int>(ds.labels[i]);
            const std::size_t row = i * static_cast<std::size_t>(Dfeat);
            for (int d = 0; d < Dfeat; ++d) out << ',' << features[row + static_cast<std::size_t>(d)];
            out << '\n';
        }

        CsvWriter summary(out_dir / "feature_extract_summary.csv");
        summary.row({"count", "feature_dim", "moment_feature_dim", "M", "num_neurons", "input_dim", "output_dim", "J2", "J4", "mu", "kBT", "dt", "tf", "Nt", "sW", "sK", "sB", "sF", "elapsed_sec", "weights_file", "backend", "feature_type"});
        summary.values(S, Dfeat, Dfeat, M, p.num_neurons, p.input_dim, p.output_dim, p.J2, p.J4, p.mu, p.kBT, p.dt, p.tf, p.nt(), sW, sK, sB, sF, elapsed, actual_weights_out.string(), backend, "mean_variance");
    }

    FeatureExtractResult res;
    res.count = S;
    res.elapsed_sec = elapsed;
    return res;
}

EvalReadoutResult run_mnist_eval_readout_moments(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& readout_in,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    if (weights_in.empty()) throw std::runtime_error("--weights-in is required for mnist-eval-readout-moments");
    if (readout_in.empty()) throw std::runtime_error("--readout-in is required for mnist-eval-readout-moments");

    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");
    ThermoWeights weights = load_thermo_weights_binary(weights_in);
    check_weight_shape(p, weights);
    ReadoutModel readout = load_readout_model_csv(readout_in);
    const int Dfeat = 2 * p.num_neurons;
    if (readout.feature_dim != Dfeat || readout.output_dim != p.output_dim) {
        throw std::runtime_error("moments readout model shape does not match 2*num_neurons feature dimension");
    }

    if (backend == "cuda") {
        thermo_cuda_set_device_for_rank(mpi_rank);
    } else if (backend != "cpu") {
        throw std::runtime_error("Unknown --backend: " + backend);
    }

    std::size_t local_count = 0;
    std::size_t local_correct = 0;
    std::vector<int> pred_vec(ds.images.size(), 0);
    std::vector<int> pred_flag(ds.images.size(), 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < ds.images.size(); idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> mean_x;
        std::vector<double> var_x;
        if (backend == "cuda") {
            simulate_image_reset_sampling_moments_cuda(ds.images[idx], p, weights, M, seed + 400000ULL + idx, mean_x, var_x);
        } else {
            simulate_image_reset_sampling_moments(ds.images[idx], p, weights, M, seed + 400000ULL + idx, mean_x, var_x);
        }
        std::vector<double> feat(static_cast<std::size_t>(Dfeat), 0.0);
        for (int d = 0; d < p.num_neurons; ++d) {
            feat[static_cast<std::size_t>(d)] = mean_x[static_cast<std::size_t>(d)];
            feat[static_cast<std::size_t>(p.num_neurons + d)] = var_x[static_cast<std::size_t>(d)];
        }
        const int pred = predict_readout_class(feat, readout, nullptr);
        pred_vec[idx] = pred;
        pred_flag[idx] = 1;
        if (pred == static_cast<int>(ds.labels[idx])) ++local_correct;
        ++local_count;
    }

    std::size_t global_count = local_count;
    std::size_t global_correct = local_correct;
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        unsigned long long lc = static_cast<unsigned long long>(local_count), gc = 0;
        unsigned long long lcor = static_cast<unsigned long long>(local_correct), gcor = 0;
        MPI_Reduce(&lc, &gc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&lcor, &gcor, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        global_count = static_cast<std::size_t>(gc);
        global_correct = static_cast<std::size_t>(gcor);
    }
#endif
    reduce_sum_int_vector_to_root(pred_vec, mpi_rank, mpi_size);
    reduce_sum_int_vector_to_root(pred_flag, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        const double acc = global_count ? static_cast<double>(global_correct) / static_cast<double>(global_count) : 0.0;
        CsvWriter summary(out_dir / "mnist_eval_readout_summary.csv");
        summary.row({"count", "correct", "accuracy", "elapsed_sec", "M", "num_neurons", "feature_dim", "input_dim", "output_dim", "dt", "tf", "Nt", "backend", "feature_type"});
        summary.values(global_count, global_correct, acc, elapsed, M, p.num_neurons, Dfeat, p.input_dim, p.output_dim, p.dt, p.tf, p.nt(), backend, "mean_variance");

        CsvWriter pred_csv(out_dir / "mnist_predictions.csv");
        pred_csv.row({"index", "label", "predicted", "correct"});
        for (std::size_t i = 0; i < ds.images.size(); ++i) {
            if (pred_flag[i] != 1) throw std::runtime_error("MPI moments evaluation did not fill every prediction exactly once");
            const int label = static_cast<int>(ds.labels[i]);
            pred_csv.values(i, label, pred_vec[i], pred_vec[i] == label ? 1 : 0);
        }
    }

    EvalReadoutResult res;
    res.count = global_count;
    res.correct = global_correct;
    res.accuracy = global_count ? static_cast<double>(global_correct) / static_cast<double>(global_count) : 0.0;
    res.elapsed_sec = elapsed;
    return res;
}


FeatureExtractResult run_mnist_extract_features_moments3(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");

    ThermoWeights weights = load_or_create_weights(p, seed, weights_in, sW, sK, sB, sF);
    check_weight_shape(p, weights);

    if (backend == "cuda") {
        thermo_cuda_set_device_for_rank(mpi_rank);
    } else if (backend != "cpu") {
        throw std::runtime_error("Unknown --backend: " + backend);
    }

    const std::size_t S = ds.images.size();
    const int N = p.num_neurons;
    const int Dfeat = 3 * N;
    std::vector<double> features(S * static_cast<std::size_t>(Dfeat), 0.0);
    std::vector<int> flags(S, 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < S; idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> mean_x;
        std::vector<double> var_x;
        std::vector<double> mu3_x;
        if (backend == "cuda") {
            simulate_image_reset_sampling_moments3_cuda(ds.images[idx], p, weights, M, seed + 500000ULL + idx, mean_x, var_x, mu3_x);
        } else {
            simulate_image_reset_sampling_moments3(ds.images[idx], p, weights, M, seed + 500000ULL + idx, mean_x, var_x, mu3_x);
        }
        const std::size_t row = idx * static_cast<std::size_t>(Dfeat);
        for (int d = 0; d < N; ++d) {
            features[row + static_cast<std::size_t>(d)] = mean_x[static_cast<std::size_t>(d)];
            features[row + static_cast<std::size_t>(N + d)] = var_x[static_cast<std::size_t>(d)];
            features[row + static_cast<std::size_t>(2 * N + d)] = mu3_x[static_cast<std::size_t>(d)];
        }
        flags[idx] = 1;
    }

    reduce_sum_double_vector_to_root(features, mpi_rank, mpi_size);
    reduce_sum_int_vector_to_root(flags, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        for (std::size_t i = 0; i < S; ++i) {
            if (flags[i] != 1) throw std::runtime_error("MPI moments3 feature extraction did not fill every sample exactly once");
        }
        const auto actual_weights_out = weights_out.empty() ? (out_dir / "thermo_weights.bin") : weights_out;
        if (weights_in.empty()) save_thermo_weights_binary(actual_weights_out, weights);

        std::ofstream out(out_dir / "features.csv");
        if (!out) throw std::runtime_error("Cannot open features.csv for writing");
        out << std::setprecision(17);
        out << "index,label";
        for (int d = 0; d < N; ++d) out << ",mean" << d;
        for (int d = 0; d < N; ++d) out << ",var" << d;
        for (int d = 0; d < N; ++d) out << ",mu3" << d;
        out << '\n';
        for (std::size_t i = 0; i < S; ++i) {
            out << i << ',' << static_cast<int>(ds.labels[i]);
            const std::size_t row = i * static_cast<std::size_t>(Dfeat);
            for (int d = 0; d < Dfeat; ++d) out << ',' << features[row + static_cast<std::size_t>(d)];
            out << '\n';
        }

        CsvWriter summary(out_dir / "feature_extract_summary.csv");
        summary.row({"count", "feature_dim", "moment_feature_dim", "M", "num_neurons", "input_dim", "output_dim", "J2", "J4", "mu", "kBT", "dt", "tf", "Nt", "sW", "sK", "sB", "sF", "elapsed_sec", "weights_file", "backend", "feature_type"});
        summary.values(S, Dfeat, Dfeat, M, p.num_neurons, p.input_dim, p.output_dim, p.J2, p.J4, p.mu, p.kBT, p.dt, p.tf, p.nt(), sW, sK, sB, sF, elapsed, actual_weights_out.string(), backend, "mean_variance_mu3");
    }

    FeatureExtractResult res;
    res.count = S;
    res.elapsed_sec = elapsed;
    return res;
}

EvalReadoutResult run_mnist_eval_readout_moments3(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& readout_in,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    if (weights_in.empty()) throw std::runtime_error("--weights-in is required for mnist-eval-readout-moments3");
    if (readout_in.empty()) throw std::runtime_error("--readout-in is required for mnist-eval-readout-moments3");

    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");
    ThermoWeights weights = load_thermo_weights_binary(weights_in);
    check_weight_shape(p, weights);
    ReadoutModel readout = load_readout_model_csv(readout_in);
    const int Dfeat = 3 * p.num_neurons;
    if (readout.feature_dim != Dfeat || readout.output_dim != p.output_dim) {
        throw std::runtime_error("moments3 readout model shape does not match 3*num_neurons feature dimension");
    }

    if (backend == "cuda") {
        thermo_cuda_set_device_for_rank(mpi_rank);
    } else if (backend != "cpu") {
        throw std::runtime_error("Unknown --backend: " + backend);
    }

    std::size_t local_count = 0;
    std::size_t local_correct = 0;
    std::vector<int> pred_vec(ds.images.size(), 0);
    std::vector<int> pred_flag(ds.images.size(), 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < ds.images.size(); idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> mean_x;
        std::vector<double> var_x;
        std::vector<double> mu3_x;
        if (backend == "cuda") {
            simulate_image_reset_sampling_moments3_cuda(ds.images[idx], p, weights, M, seed + 600000ULL + idx, mean_x, var_x, mu3_x);
        } else {
            simulate_image_reset_sampling_moments3(ds.images[idx], p, weights, M, seed + 600000ULL + idx, mean_x, var_x, mu3_x);
        }
        std::vector<double> feat(static_cast<std::size_t>(Dfeat), 0.0);
        for (int d = 0; d < p.num_neurons; ++d) {
            feat[static_cast<std::size_t>(d)] = mean_x[static_cast<std::size_t>(d)];
            feat[static_cast<std::size_t>(p.num_neurons + d)] = var_x[static_cast<std::size_t>(d)];
            feat[static_cast<std::size_t>(2 * p.num_neurons + d)] = mu3_x[static_cast<std::size_t>(d)];
        }
        const int pred = predict_readout_class(feat, readout, nullptr);
        pred_vec[idx] = pred;
        pred_flag[idx] = 1;
        if (pred == static_cast<int>(ds.labels[idx])) ++local_correct;
        ++local_count;
    }

    std::size_t global_count = local_count;
    std::size_t global_correct = local_correct;
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        unsigned long long lc = static_cast<unsigned long long>(local_count), gc = 0;
        unsigned long long lcor = static_cast<unsigned long long>(local_correct), gcor = 0;
        MPI_Reduce(&lc, &gc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&lcor, &gcor, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        global_count = static_cast<std::size_t>(gc);
        global_correct = static_cast<std::size_t>(gcor);
    }
#endif
    reduce_sum_int_vector_to_root(pred_vec, mpi_rank, mpi_size);
    reduce_sum_int_vector_to_root(pred_flag, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        const double acc = global_count ? static_cast<double>(global_correct) / static_cast<double>(global_count) : 0.0;
        CsvWriter summary(out_dir / "mnist_eval_readout_summary.csv");
        summary.row({"count", "correct", "accuracy", "elapsed_sec", "M", "num_neurons", "feature_dim", "input_dim", "output_dim", "dt", "tf", "Nt", "backend", "feature_type"});
        summary.values(global_count, global_correct, acc, elapsed, M, p.num_neurons, Dfeat, p.input_dim, p.output_dim, p.dt, p.tf, p.nt(), backend, "mean_variance_mu3");

        CsvWriter pred_csv(out_dir / "mnist_predictions.csv");
        pred_csv.row({"index", "label", "predicted", "correct"});
        for (std::size_t i = 0; i < ds.images.size(); ++i) {
            if (pred_flag[i] != 1) throw std::runtime_error("MPI moments3 evaluation did not fill every prediction exactly once");
            const int label = static_cast<int>(ds.labels[i]);
            pred_csv.values(i, label, pred_vec[i], pred_vec[i] == label ? 1 : 0);
        }
    }

    EvalReadoutResult res;
    res.count = global_count;
    res.correct = global_correct;
    res.accuracy = global_count ? static_cast<double>(global_correct) / static_cast<double>(global_count) : 0.0;
    res.elapsed_sec = elapsed;
    return res;
}



FeatureExtractResult run_mnist_extract_features_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");

    ThermoWeights weights = load_or_create_weights(p, seed, weights_in, sW, sK, sB, sF);
    check_weight_shape(p, weights);

    if (backend == "cuda") {
        thermo_cuda_set_device_for_rank(mpi_rank);
    } else if (backend != "cpu") {
        throw std::runtime_error("Unknown --backend: " + backend);
    }

    const std::size_t S = ds.images.size();
    const int N = p.num_neurons;
    const int Dfeat = 3 * N;
    std::vector<double> features(S * static_cast<std::size_t>(Dfeat), 0.0);
    std::vector<int> flags(S, 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < S; idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> ex1, ex2, ex4;
        if (backend == "cuda") {
            simulate_image_reset_sampling_energy_cuda(ds.images[idx], p, weights, M, seed + 700000ULL + idx, ex1, ex2, ex4);
        } else {
            simulate_image_reset_sampling_energy(ds.images[idx], p, weights, M, seed + 700000ULL + idx, ex1, ex2, ex4);
        }
        const std::size_t row = idx * static_cast<std::size_t>(Dfeat);
        for (int d = 0; d < N; ++d) {
            features[row + static_cast<std::size_t>(d)] = ex1[static_cast<std::size_t>(d)];
            features[row + static_cast<std::size_t>(N + d)] = ex2[static_cast<std::size_t>(d)];
            features[row + static_cast<std::size_t>(2 * N + d)] = ex4[static_cast<std::size_t>(d)];
        }
        flags[idx] = 1;
    }

    reduce_sum_double_vector_to_root(features, mpi_rank, mpi_size);
    reduce_sum_int_vector_to_root(flags, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        for (std::size_t i = 0; i < S; ++i) {
            if (flags[i] != 1) throw std::runtime_error("MPI energy feature extraction did not fill every sample exactly once");
        }
        const auto actual_weights_out = weights_out.empty() ? (out_dir / "thermo_weights.bin") : weights_out;
        if (weights_in.empty()) save_thermo_weights_binary(actual_weights_out, weights);

        std::ofstream out(out_dir / "features.csv");
        if (!out) throw std::runtime_error("Cannot open features.csv for writing");
        out << std::setprecision(17);
        out << "index,label";
        for (int d = 0; d < N; ++d) out << ",ex1" << d;
        for (int d = 0; d < N; ++d) out << ",ex2" << d;
        for (int d = 0; d < N; ++d) out << ",ex4" << d;
        out << '\n';
        for (std::size_t i = 0; i < S; ++i) {
            out << i << ',' << static_cast<int>(ds.labels[i]);
            const std::size_t row = i * static_cast<std::size_t>(Dfeat);
            for (int d = 0; d < Dfeat; ++d) out << ',' << features[row + static_cast<std::size_t>(d)];
            out << '\n';
        }

        CsvWriter summary(out_dir / "feature_extract_summary.csv");
        summary.row({"count", "feature_dim", "energy_feature_dim", "M", "num_neurons", "input_dim", "output_dim", "J2", "J4", "mu", "kBT", "dt", "tf", "Nt", "sW", "sK", "sB", "sF", "elapsed_sec", "weights_file", "backend", "feature_type"});
        summary.values(S, Dfeat, Dfeat, M, p.num_neurons, p.input_dim, p.output_dim, p.J2, p.J4, p.mu, p.kBT, p.dt, p.tf, p.nt(), sW, sK, sB, sF, elapsed, actual_weights_out.string(), backend, "ex1_ex2_ex4");
    }

    FeatureExtractResult res;
    res.count = S;
    res.elapsed_sec = elapsed;
    return res;
}

EvalReadoutResult run_mnist_eval_readout_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& readout_in,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    if (weights_in.empty()) throw std::runtime_error("--weights-in is required for mnist-eval-readout-energy");
    if (readout_in.empty()) throw std::runtime_error("--readout-in is required for mnist-eval-readout-energy");

    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");
    ThermoWeights weights = load_thermo_weights_binary(weights_in);
    check_weight_shape(p, weights);
    ReadoutModel readout = load_readout_model_csv(readout_in);
    const int Dfeat = 3 * p.num_neurons;
    if (readout.feature_dim != Dfeat || readout.output_dim != p.output_dim) {
        throw std::runtime_error("energy readout model shape does not match 3*num_neurons feature dimension");
    }

    if (backend == "cuda") {
        thermo_cuda_set_device_for_rank(mpi_rank);
    } else if (backend != "cpu") {
        throw std::runtime_error("Unknown --backend: " + backend);
    }

    std::size_t local_count = 0;
    std::size_t local_correct = 0;
    std::vector<int> pred_vec(ds.images.size(), 0);
    std::vector<int> pred_flag(ds.images.size(), 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < ds.images.size(); idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> ex1, ex2, ex4;
        if (backend == "cuda") {
            simulate_image_reset_sampling_energy_cuda(ds.images[idx], p, weights, M, seed + 800000ULL + idx, ex1, ex2, ex4);
        } else {
            simulate_image_reset_sampling_energy(ds.images[idx], p, weights, M, seed + 800000ULL + idx, ex1, ex2, ex4);
        }
        std::vector<double> feat(static_cast<std::size_t>(Dfeat), 0.0);
        for (int d = 0; d < p.num_neurons; ++d) {
            feat[static_cast<std::size_t>(d)] = ex1[static_cast<std::size_t>(d)];
            feat[static_cast<std::size_t>(p.num_neurons + d)] = ex2[static_cast<std::size_t>(d)];
            feat[static_cast<std::size_t>(2 * p.num_neurons + d)] = ex4[static_cast<std::size_t>(d)];
        }
        const int pred = predict_readout_class(feat, readout, nullptr);
        pred_vec[idx] = pred;
        pred_flag[idx] = 1;
        if (pred == static_cast<int>(ds.labels[idx])) ++local_correct;
        ++local_count;
    }

    std::size_t global_count = local_count;
    std::size_t global_correct = local_correct;
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        unsigned long long lc = static_cast<unsigned long long>(local_count), gc = 0;
        unsigned long long lcor = static_cast<unsigned long long>(local_correct), gcor = 0;
        MPI_Reduce(&lc, &gc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&lcor, &gcor, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        global_count = static_cast<std::size_t>(gc);
        global_correct = static_cast<std::size_t>(gcor);
    }
#endif
    reduce_sum_int_vector_to_root(pred_vec, mpi_rank, mpi_size);
    reduce_sum_int_vector_to_root(pred_flag, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        const double acc = global_count ? static_cast<double>(global_correct) / static_cast<double>(global_count) : 0.0;
        CsvWriter summary(out_dir / "mnist_eval_readout_summary.csv");
        summary.row({"count", "correct", "accuracy", "elapsed_sec", "M", "num_neurons", "feature_dim", "input_dim", "output_dim", "dt", "tf", "Nt", "backend", "feature_type"});
        summary.values(global_count, global_correct, acc, elapsed, M, p.num_neurons, Dfeat, p.input_dim, p.output_dim, p.dt, p.tf, p.nt(), backend, "ex1_ex2_ex4");

        CsvWriter pred_csv(out_dir / "mnist_predictions.csv");
        pred_csv.row({"index", "label", "predicted", "correct"});
        for (std::size_t i = 0; i < ds.images.size(); ++i) {
            if (pred_flag[i] != 1) throw std::runtime_error("MPI energy evaluation did not fill every prediction exactly once");
            const int label = static_cast<int>(ds.labels[i]);
            pred_csv.values(i, label, pred_vec[i], pred_vec[i] == label ? 1 : 0);
        }
    }

    EvalReadoutResult res;
    res.count = global_count;
    res.correct = global_correct;
    res.accuracy = global_count ? static_cast<double>(global_correct) / static_cast<double>(global_count) : 0.0;
    res.elapsed_sec = elapsed;
    return res;
}


FeatureExtractResult run_csv_extract_features_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& csv_input,
    const std::filesystem::path& csv_labels,
    std::size_t max_samples,
    double csv_scale,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& weights_out,
    double sW,
    double sK,
    double sB,
    double sF,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_csv_dataset(csv_input, csv_labels, max_samples, csv_scale);
    if (ds.images.empty()) throw std::runtime_error("Empty CSV dataset");
    if (p.input_dim != static_cast<int>(ds.images[0].size())) {
        throw std::runtime_error("network input_dim must match CSV feature dimension");
    }

    ThermoWeights weights = load_or_create_weights(p, seed, weights_in, sW, sK, sB, sF);
    check_weight_shape(p, weights);

    if (backend == "cuda") {
        thermo_cuda_set_device_for_rank(mpi_rank);
    } else if (backend != "cpu") {
        throw std::runtime_error("Unknown --backend: " + backend);
    }

    const std::size_t S = ds.images.size();
    const int N = p.num_neurons;
    const int Dfeat = 3 * N;
    std::vector<double> features(S * static_cast<std::size_t>(Dfeat), 0.0);
    std::vector<int> flags(S, 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < S; idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> ex1, ex2, ex4;
        if (backend == "cuda") {
            simulate_image_reset_sampling_energy_cuda(ds.images[idx], p, weights, M, seed + 1700000ULL + idx, ex1, ex2, ex4);
        } else {
            simulate_image_reset_sampling_energy(ds.images[idx], p, weights, M, seed + 1700000ULL + idx, ex1, ex2, ex4);
        }
        const std::size_t row = idx * static_cast<std::size_t>(Dfeat);
        for (int d = 0; d < N; ++d) {
            features[row + static_cast<std::size_t>(d)] = ex1[static_cast<std::size_t>(d)];
            features[row + static_cast<std::size_t>(N + d)] = ex2[static_cast<std::size_t>(d)];
            features[row + static_cast<std::size_t>(2 * N + d)] = ex4[static_cast<std::size_t>(d)];
        }
        flags[idx] = 1;
    }

    reduce_sum_double_vector_to_root(features, mpi_rank, mpi_size);
    reduce_sum_int_vector_to_root(flags, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        for (std::size_t i = 0; i < S; ++i) {
            if (flags[i] != 1) throw std::runtime_error("MPI CSV energy feature extraction did not fill every sample exactly once");
        }
        const auto actual_weights_out = weights_out.empty() ? (out_dir / "thermo_weights.bin") : weights_out;
        if (weights_in.empty()) save_thermo_weights_binary(actual_weights_out, weights);

        std::ofstream out(out_dir / "features.csv");
        if (!out) throw std::runtime_error("Cannot open features.csv for writing");
        out << std::setprecision(17);
        out << "index,label";
        for (int d = 0; d < N; ++d) out << ",ex1" << d;
        for (int d = 0; d < N; ++d) out << ",ex2" << d;
        for (int d = 0; d < N; ++d) out << ",ex4" << d;
        out << '\n';
        for (std::size_t i = 0; i < S; ++i) {
            out << i << ',' << static_cast<int>(ds.labels[i]);
            const std::size_t row = i * static_cast<std::size_t>(Dfeat);
            for (int d = 0; d < Dfeat; ++d) out << ',' << features[row + static_cast<std::size_t>(d)];
            out << '\n';
        }

        CsvWriter summary(out_dir / "feature_extract_summary.csv");
        summary.row({"count", "feature_dim", "energy_feature_dim", "M", "num_neurons", "input_dim", "output_dim", "J2", "J4", "mu", "kBT", "dt", "tf", "Nt", "sW", "sK", "sB", "sF", "elapsed_sec", "weights_file", "backend", "data_format", "csv_input", "feature_type"});
        summary.values(S, Dfeat, Dfeat, M, p.num_neurons, p.input_dim, p.output_dim, p.J2, p.J4, p.mu, p.kBT, p.dt, p.tf, p.nt(), sW, sK, sB, sF, elapsed, actual_weights_out.string(), backend, "csv", csv_input.string(), "ex1_ex2_ex4");
    }

    FeatureExtractResult res;
    res.count = S;
    res.elapsed_sec = elapsed;
    return res;
}

EvalReadoutResult run_csv_eval_readout_energy(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& csv_input,
    const std::filesystem::path& csv_labels,
    std::size_t max_samples,
    double csv_scale,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    const std::filesystem::path& weights_in,
    const std::filesystem::path& readout_in,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    if (weights_in.empty()) throw std::runtime_error("--weights-in is required for eval-readout-energy-csv");
    if (readout_in.empty()) throw std::runtime_error("--readout-in is required for eval-readout-energy-csv");

    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_csv_dataset(csv_input, csv_labels, max_samples, csv_scale);
    if (ds.images.empty()) throw std::runtime_error("Empty CSV dataset");
    if (p.input_dim != static_cast<int>(ds.images[0].size())) {
        throw std::runtime_error("network input_dim must match CSV feature dimension");
    }
    ThermoWeights weights = load_thermo_weights_binary(weights_in);
    check_weight_shape(p, weights);
    ReadoutModel readout = load_readout_model_csv(readout_in);
    const int Dfeat = 3 * p.num_neurons;
    if (readout.feature_dim != Dfeat || readout.output_dim != p.output_dim) {
        throw std::runtime_error("energy readout model shape does not match 3*num_neurons feature dimension");
    }

    if (backend == "cuda") thermo_cuda_set_device_for_rank(mpi_rank);
    else if (backend != "cpu") throw std::runtime_error("Unknown --backend: " + backend);

    std::size_t local_count = 0;
    std::size_t local_correct = 0;
    std::vector<int> pred_vec(ds.images.size(), 0);
    std::vector<int> pred_flag(ds.images.size(), 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < ds.images.size(); idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> ex1, ex2, ex4;
        if (backend == "cuda") simulate_image_reset_sampling_energy_cuda(ds.images[idx], p, weights, M, seed + 1800000ULL + idx, ex1, ex2, ex4);
        else simulate_image_reset_sampling_energy(ds.images[idx], p, weights, M, seed + 1800000ULL + idx, ex1, ex2, ex4);

        std::vector<double> feat(static_cast<std::size_t>(Dfeat), 0.0);
        for (int d = 0; d < p.num_neurons; ++d) {
            feat[static_cast<std::size_t>(d)] = ex1[static_cast<std::size_t>(d)];
            feat[static_cast<std::size_t>(p.num_neurons + d)] = ex2[static_cast<std::size_t>(d)];
            feat[static_cast<std::size_t>(2 * p.num_neurons + d)] = ex4[static_cast<std::size_t>(d)];
        }
        const int pred = predict_readout_class(feat, readout, nullptr);
        pred_vec[idx] = pred;
        pred_flag[idx] = 1;
        if (pred == static_cast<int>(ds.labels[idx])) ++local_correct;
        ++local_count;
    }

    std::size_t global_count = local_count;
    std::size_t global_correct = local_correct;
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        unsigned long long lc = static_cast<unsigned long long>(local_count), gc = 0;
        unsigned long long lcor = static_cast<unsigned long long>(local_correct), gcor = 0;
        MPI_Reduce(&lc, &gc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&lcor, &gcor, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        global_count = static_cast<std::size_t>(gc);
        global_correct = static_cast<std::size_t>(gcor);
    }
#endif
    reduce_sum_int_vector_to_root(pred_vec, mpi_rank, mpi_size);
    reduce_sum_int_vector_to_root(pred_flag, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        const double acc = global_count ? static_cast<double>(global_correct) / static_cast<double>(global_count) : 0.0;
        CsvWriter summary(out_dir / "eval_readout_summary.csv");
        summary.row({"count", "correct", "accuracy", "elapsed_sec", "M", "num_neurons", "feature_dim", "input_dim", "output_dim", "dt", "tf", "Nt", "backend", "data_format", "feature_type"});
        summary.values(global_count, global_correct, acc, elapsed, M, p.num_neurons, Dfeat, p.input_dim, p.output_dim, p.dt, p.tf, p.nt(), backend, "csv", "ex1_ex2_ex4");

        CsvWriter pred_csv(out_dir / "predictions.csv");
        pred_csv.row({"index", "label", "predicted", "correct"});
        for (std::size_t i = 0; i < ds.images.size(); ++i) {
            if (pred_flag[i] != 1) throw std::runtime_error("MPI CSV energy evaluation did not fill every prediction exactly once");
            const int label = static_cast<int>(ds.labels[i]);
            pred_csv.values(i, label, pred_vec[i], pred_vec[i] == label ? 1 : 0);
        }
    }

    EvalReadoutResult res;
    res.count = global_count;
    res.correct = global_correct;
    res.accuracy = global_count ? static_cast<double>(global_correct) / static_cast<double>(global_count) : 0.0;
    res.elapsed_sec = elapsed;
    return res;
}

} // namespace thermo
