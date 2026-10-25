#include "thermo_network.hpp"
#include "csv_writer.hpp"
#include "mnist_loader.hpp"
#include "rng.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#if THERMO_USE_MPI
#include <mpi.h>
#endif

namespace thermo {

namespace {

int local_replica_count(int M_total, int rank, int size) {
    const int base = M_total / size;
    const int rem = M_total % size;
    return base + (rank < rem ? 1 : 0);
}

void allreduce_sum_vector(std::vector<double>& v, int mpi_size) {
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        std::vector<double> tmp(v.size(), 0.0);
        MPI_Allreduce(v.data(), tmp.data(), static_cast<int>(v.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        v.swap(tmp);
    }
#else
    (void)mpi_size;
#endif
}

std::vector<double> compute_input_field(const std::vector<double>& image, const ThermoNetworkParams& p, const ThermoWeights& w) {
    if (static_cast<int>(image.size()) != p.input_dim) {
        throw std::runtime_error("image size does not match input_dim");
    }
    std::vector<double> h(static_cast<std::size_t>(p.num_neurons), 0.0);
#pragma omp parallel for schedule(static)
    for (int i = 0; i < p.num_neurons; ++i) {
        double s = w.b[static_cast<std::size_t>(i)];
        const std::size_t row = static_cast<std::size_t>(i) * static_cast<std::size_t>(p.input_dim);
        for (int k = 0; k < p.input_dim; ++k) {
            s += w.K[row + static_cast<std::size_t>(k)] * image[static_cast<std::size_t>(k)];
        }
        h[static_cast<std::size_t>(i)] = s;
    }
    return h;
}

} // namespace

ThermoWeights init_random_weights(
    const ThermoNetworkParams& p,
    std::uint64_t seed,
    double sW,
    double sK,
    double sB,
    double sF) {

    GaussianRng rng(seed);
    ThermoWeights w;
    w.num_neurons = p.num_neurons;
    w.input_dim = p.input_dim;
    w.output_dim = p.output_dim;
    w.W.assign(static_cast<std::size_t>(p.num_neurons) * p.num_neurons, 0.0);
    w.K.assign(static_cast<std::size_t>(p.num_neurons) * p.input_dim, 0.0);
    w.b.assign(static_cast<std::size_t>(p.num_neurons), 0.0);
    w.Fout.assign(static_cast<std::size_t>(p.output_dim) * p.num_neurons, 0.0);
    w.gout.assign(static_cast<std::size_t>(p.output_dim), 0.0);

    const double w_scale = sW / std::sqrt(static_cast<double>(std::max(1, p.num_neurons)));
    const double k_scale = sK / std::sqrt(static_cast<double>(std::max(1, p.input_dim)));
    const double f_scale = sF / std::sqrt(static_cast<double>(std::max(1, p.num_neurons)));

    for (int i = 0; i < p.num_neurons; ++i) {
        for (int j = 0; j < p.num_neurons; ++j) {
            if (i == j) continue;
            // Symmetry is not required for this digital forward model, but smaller scale is important for stability.
            w.W[static_cast<std::size_t>(i) * p.num_neurons + j] = w_scale * rng.normal();
        }
    }
    for (double& v : w.K) v = k_scale * rng.normal();
    for (double& v : w.b) v = sB * rng.normal();
    for (double& v : w.Fout) v = f_scale * rng.normal();
    for (double& v : w.gout) v = 0.01 * rng.normal();
    return w;
}

void simulate_image_reset_sampling(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x) {

    if (M <= 0) throw std::runtime_error("M must be positive");
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("weights shape does not match network params");
    }

    const int N = p.num_neurons;
    const int Nt = p.nt();
    const std::vector<double> h = compute_input_field(image, p, w);

    std::vector<double> global_sum(static_cast<std::size_t>(N), 0.0);

#pragma omp parallel
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
        const int nth = omp_get_num_threads();
#else
        const int tid = 0;
        const int nth = 1;
#endif
        std::vector<double> local_sum(static_cast<std::size_t>(N), 0.0);
        std::vector<double> x(static_cast<std::size_t>(N), p.x0);
        std::vector<double> x_next(static_cast<std::size_t>(N), p.x0);
        GaussianRng rng(make_seed(seed, 0, tid, 0, 0, 600));

        for (int m = tid; m < M; m += nth) {
            std::fill(x.begin(), x.end(), p.x0);
            for (int n = 0; n < Nt; ++n) {
                for (int i = 0; i < N; ++i) {
                    double coupling = 0.0;
                    const std::size_t row = static_cast<std::size_t>(i) * N;
                    for (int j = 0; j < N; ++j) {
                        coupling += w.W[row + static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(j)];
                    }
                    const double xi = clip_value(x[static_cast<std::size_t>(i)], p.use_clip, p.clip_x);
                    const double drift = -2.0 * p.J2 * xi - 4.0 * p.J4 * xi * xi * xi + h[static_cast<std::size_t>(i)] + coupling;
                    double xn = x[static_cast<std::size_t>(i)] + p.drift_scale() * drift + p.noise_scale() * rng.normal();
                    xn = clip_value(xn, p.use_clip, p.clip_x);
                    x_next[static_cast<std::size_t>(i)] = xn;
                }
                x.swap(x_next);
            }
            for (int i = 0; i < N; ++i) local_sum[static_cast<std::size_t>(i)] += x[static_cast<std::size_t>(i)];
        }

#pragma omp critical
        {
            for (int i = 0; i < N; ++i) global_sum[static_cast<std::size_t>(i)] += local_sum[static_cast<std::size_t>(i)];
        }
    }

    mean_x.assign(static_cast<std::size_t>(N), 0.0);
    for (int i = 0; i < N; ++i) mean_x[static_cast<std::size_t>(i)] = global_sum[static_cast<std::size_t>(i)] / static_cast<double>(M);
}


void simulate_image_reset_sampling_moments(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x) {

    if (M <= 0) throw std::runtime_error("M must be positive");
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("weights shape does not match network params");
    }

    const int N = p.num_neurons;
    const int Nt = p.nt();
    const std::vector<double> h = compute_input_field(image, p, w);

    std::vector<double> global_sum(static_cast<std::size_t>(N), 0.0);
    std::vector<double> global_sum_sq(static_cast<std::size_t>(N), 0.0);

#pragma omp parallel
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
        const int nth = omp_get_num_threads();
#else
        const int tid = 0;
        const int nth = 1;
#endif
        std::vector<double> local_sum(static_cast<std::size_t>(N), 0.0);
        std::vector<double> local_sum_sq(static_cast<std::size_t>(N), 0.0);
        std::vector<double> x(static_cast<std::size_t>(N), p.x0);
        std::vector<double> x_next(static_cast<std::size_t>(N), p.x0);
        GaussianRng rng(make_seed(seed, 0, tid, 0, 0, 660));

        for (int m = tid; m < M; m += nth) {
            std::fill(x.begin(), x.end(), p.x0);
            for (int n = 0; n < Nt; ++n) {
                for (int i = 0; i < N; ++i) {
                    double coupling = 0.0;
                    const std::size_t row = static_cast<std::size_t>(i) * N;
                    for (int j = 0; j < N; ++j) {
                        coupling += w.W[row + static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(j)];
                    }
                    const double xi = clip_value(x[static_cast<std::size_t>(i)], p.use_clip, p.clip_x);
                    const double drift = -2.0 * p.J2 * xi - 4.0 * p.J4 * xi * xi * xi + h[static_cast<std::size_t>(i)] + coupling;
                    double xn = x[static_cast<std::size_t>(i)] + p.drift_scale() * drift + p.noise_scale() * rng.normal();
                    xn = clip_value(xn, p.use_clip, p.clip_x);
                    x_next[static_cast<std::size_t>(i)] = xn;
                }
                x.swap(x_next);
            }
            for (int i = 0; i < N; ++i) {
                const double xi = x[static_cast<std::size_t>(i)];
                local_sum[static_cast<std::size_t>(i)] += xi;
                local_sum_sq[static_cast<std::size_t>(i)] += xi * xi;
            }
        }

#pragma omp critical
        {
            for (int i = 0; i < N; ++i) {
                global_sum[static_cast<std::size_t>(i)] += local_sum[static_cast<std::size_t>(i)];
                global_sum_sq[static_cast<std::size_t>(i)] += local_sum_sq[static_cast<std::size_t>(i)];
            }
        }
    }

    mean_x.assign(static_cast<std::size_t>(N), 0.0);
    var_x.assign(static_cast<std::size_t>(N), 0.0);
    const double invM = 1.0 / static_cast<double>(M);
    for (int i = 0; i < N; ++i) {
        const double mean = global_sum[static_cast<std::size_t>(i)] * invM;
        const double ex2 = global_sum_sq[static_cast<std::size_t>(i)] * invM;
        mean_x[static_cast<std::size_t>(i)] = mean;
        var_x[static_cast<std::size_t>(i)] = std::max(0.0, ex2 - mean * mean);
    }
}


void simulate_image_reset_sampling_moments3(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x,
    std::vector<double>& mu3_x) {

    if (M <= 0) throw std::runtime_error("M must be positive");
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("weights shape does not match network params");
    }

    const int N = p.num_neurons;
    const int Nt = p.nt();
    const std::vector<double> h = compute_input_field(image, p, w);

    std::vector<double> global_sum(static_cast<std::size_t>(N), 0.0);
    std::vector<double> global_sum_sq(static_cast<std::size_t>(N), 0.0);
    std::vector<double> global_sum_cu(static_cast<std::size_t>(N), 0.0);

#pragma omp parallel
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
        const int nth = omp_get_num_threads();
#else
        const int tid = 0;
        const int nth = 1;
#endif
        std::vector<double> local_sum(static_cast<std::size_t>(N), 0.0);
        std::vector<double> local_sum_sq(static_cast<std::size_t>(N), 0.0);
        std::vector<double> local_sum_cu(static_cast<std::size_t>(N), 0.0);
        std::vector<double> x(static_cast<std::size_t>(N), p.x0);
        std::vector<double> x_next(static_cast<std::size_t>(N), p.x0);
        GaussianRng rng(make_seed(seed, 0, tid, 0, 0, 770));

        for (int m = tid; m < M; m += nth) {
            std::fill(x.begin(), x.end(), p.x0);
            for (int n = 0; n < Nt; ++n) {
                for (int i = 0; i < N; ++i) {
                    double coupling = 0.0;
                    const std::size_t row = static_cast<std::size_t>(i) * N;
                    for (int j = 0; j < N; ++j) {
                        coupling += w.W[row + static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(j)];
                    }
                    const double xi = clip_value(x[static_cast<std::size_t>(i)], p.use_clip, p.clip_x);
                    const double drift = -2.0 * p.J2 * xi - 4.0 * p.J4 * xi * xi * xi + h[static_cast<std::size_t>(i)] + coupling;
                    double xn = x[static_cast<std::size_t>(i)] + p.drift_scale() * drift + p.noise_scale() * rng.normal();
                    xn = clip_value(xn, p.use_clip, p.clip_x);
                    x_next[static_cast<std::size_t>(i)] = xn;
                }
                x.swap(x_next);
            }
            for (int i = 0; i < N; ++i) {
                const double xi = x[static_cast<std::size_t>(i)];
                const double x2 = xi * xi;
                local_sum[static_cast<std::size_t>(i)] += xi;
                local_sum_sq[static_cast<std::size_t>(i)] += x2;
                local_sum_cu[static_cast<std::size_t>(i)] += x2 * xi;
            }
        }

#pragma omp critical
        {
            for (int i = 0; i < N; ++i) {
                global_sum[static_cast<std::size_t>(i)] += local_sum[static_cast<std::size_t>(i)];
                global_sum_sq[static_cast<std::size_t>(i)] += local_sum_sq[static_cast<std::size_t>(i)];
                global_sum_cu[static_cast<std::size_t>(i)] += local_sum_cu[static_cast<std::size_t>(i)];
            }
        }
    }

    mean_x.assign(static_cast<std::size_t>(N), 0.0);
    var_x.assign(static_cast<std::size_t>(N), 0.0);
    mu3_x.assign(static_cast<std::size_t>(N), 0.0);
    const double invM = 1.0 / static_cast<double>(M);
    for (int i = 0; i < N; ++i) {
        const double mean = global_sum[static_cast<std::size_t>(i)] * invM;
        const double ex2 = global_sum_sq[static_cast<std::size_t>(i)] * invM;
        const double ex3 = global_sum_cu[static_cast<std::size_t>(i)] * invM;
        const double var = std::max(0.0, ex2 - mean * mean);
        // Third central moment: E[(X - mean)^3] = E[X^3] - 3*mean*E[X^2] + 2*mean^3.
        const double mu3 = ex3 - 3.0 * mean * ex2 + 2.0 * mean * mean * mean;
        mean_x[static_cast<std::size_t>(i)] = mean;
        var_x[static_cast<std::size_t>(i)] = var;
        mu3_x[static_cast<std::size_t>(i)] = mu3;
    }
}


void simulate_image_reset_sampling_energy(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& ex1,
    std::vector<double>& ex2,
    std::vector<double>& ex4) {

    if (M <= 0) throw std::runtime_error("M must be positive");
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("weights shape does not match network params");
    }

    const int N = p.num_neurons;
    const int Nt = p.nt();
    const std::vector<double> h = compute_input_field(image, p, w);

    std::vector<double> global_sum1(static_cast<std::size_t>(N), 0.0);
    std::vector<double> global_sum2(static_cast<std::size_t>(N), 0.0);
    std::vector<double> global_sum4(static_cast<std::size_t>(N), 0.0);

#pragma omp parallel
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
        const int nth = omp_get_num_threads();
#else
        const int tid = 0;
        const int nth = 1;
#endif
        std::vector<double> local_sum1(static_cast<std::size_t>(N), 0.0);
        std::vector<double> local_sum2(static_cast<std::size_t>(N), 0.0);
        std::vector<double> local_sum4(static_cast<std::size_t>(N), 0.0);
        std::vector<double> x(static_cast<std::size_t>(N), p.x0);
        std::vector<double> x_next(static_cast<std::size_t>(N), p.x0);
        GaussianRng rng(make_seed(seed, 0, tid, 0, 0, 880));

        for (int m = tid; m < M; m += nth) {
            std::fill(x.begin(), x.end(), p.x0);
            for (int n = 0; n < Nt; ++n) {
                for (int i = 0; i < N; ++i) {
                    double coupling = 0.0;
                    const std::size_t row = static_cast<std::size_t>(i) * N;
                    for (int j = 0; j < N; ++j) {
                        coupling += w.W[row + static_cast<std::size_t>(j)] * x[static_cast<std::size_t>(j)];
                    }
                    const double xi = clip_value(x[static_cast<std::size_t>(i)], p.use_clip, p.clip_x);
                    const double drift = -2.0 * p.J2 * xi - 4.0 * p.J4 * xi * xi * xi + h[static_cast<std::size_t>(i)] + coupling;
                    double xn = x[static_cast<std::size_t>(i)] + p.drift_scale() * drift + p.noise_scale() * rng.normal();
                    xn = clip_value(xn, p.use_clip, p.clip_x);
                    x_next[static_cast<std::size_t>(i)] = xn;
                }
                x.swap(x_next);
            }
            for (int i = 0; i < N; ++i) {
                const double xi = x[static_cast<std::size_t>(i)];
                const double x2 = xi * xi;
                local_sum1[static_cast<std::size_t>(i)] += xi;
                local_sum2[static_cast<std::size_t>(i)] += x2;
                local_sum4[static_cast<std::size_t>(i)] += x2 * x2;
            }
        }

#pragma omp critical
        {
            for (int i = 0; i < N; ++i) {
                global_sum1[static_cast<std::size_t>(i)] += local_sum1[static_cast<std::size_t>(i)];
                global_sum2[static_cast<std::size_t>(i)] += local_sum2[static_cast<std::size_t>(i)];
                global_sum4[static_cast<std::size_t>(i)] += local_sum4[static_cast<std::size_t>(i)];
            }
        }
    }

    ex1.assign(static_cast<std::size_t>(N), 0.0);
    ex2.assign(static_cast<std::size_t>(N), 0.0);
    ex4.assign(static_cast<std::size_t>(N), 0.0);
    const double invM = 1.0 / static_cast<double>(M);
    for (int i = 0; i < N; ++i) {
        ex1[static_cast<std::size_t>(i)] = global_sum1[static_cast<std::size_t>(i)] * invM;
        ex2[static_cast<std::size_t>(i)] = global_sum2[static_cast<std::size_t>(i)] * invM;
        ex4[static_cast<std::size_t>(i)] = global_sum4[static_cast<std::size_t>(i)] * invM;
    }
}

int predict_class(const std::vector<double>& mean_x, const ThermoWeights& w, std::vector<double>* scores_out) {
    if (static_cast<int>(mean_x.size()) != w.num_neurons) throw std::runtime_error("mean_x size mismatch");
    std::vector<double> scores(static_cast<std::size_t>(w.output_dim), 0.0);
    for (int c = 0; c < w.output_dim; ++c) {
        double s = w.gout[static_cast<std::size_t>(c)];
        const std::size_t row = static_cast<std::size_t>(c) * w.num_neurons;
        for (int i = 0; i < w.num_neurons; ++i) s += w.Fout[row + static_cast<std::size_t>(i)] * mean_x[static_cast<std::size_t>(i)];
        scores[static_cast<std::size_t>(c)] = s;
    }
    const int pred = static_cast<int>(std::distance(scores.begin(), std::max_element(scores.begin(), scores.end())));
    if (scores_out) *scores_out = scores;
    return pred;
}

void run_network_demo(
    const std::filesystem::path& out_dir,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    int mpi_rank,
    int mpi_size) {

    const int M_local = local_replica_count(M, mpi_rank, mpi_size);
    const auto weights = init_random_weights(p, seed + 9000ULL);

    // A deterministic synthetic input vector in [0,1].
    std::vector<double> image(static_cast<std::size_t>(p.input_dim), 0.0);
    for (int k = 0; k < p.input_dim; ++k) {
        image[static_cast<std::size_t>(k)] = 0.5 + 0.5 * std::sin(0.017 * static_cast<double>(k));
    }

    // Each MPI rank simulates a subset of reset replicas and contributes mean features.
    std::vector<double> local_mean;
    simulate_image_reset_sampling(image, p, weights, M_local, seed + 1234ULL + static_cast<std::uint64_t>(mpi_rank), local_mean);
    for (double& v : local_mean) v *= static_cast<double>(M_local);
    allreduce_sum_vector(local_mean, mpi_size);
    std::vector<double> mean_x(static_cast<std::size_t>(p.num_neurons), 0.0);
    for (int i = 0; i < p.num_neurons; ++i) mean_x[static_cast<std::size_t>(i)] = local_mean[static_cast<std::size_t>(i)] / static_cast<double>(M);

    if (mpi_rank == 0) {
        std::vector<double> scores;
        int pred = predict_class(mean_x, weights, &scores);
        CsvWriter fx(out_dir / "network_demo_mean_x.csv");
        fx.row({"neuron", "mean_x"});
        for (int i = 0; i < p.num_neurons; ++i) fx.values(i, mean_x[static_cast<std::size_t>(i)]);

        CsvWriter fs(out_dir / "network_demo_scores.csv");
        fs.row({"class", "score", "predicted"});
        for (int c = 0; c < p.output_dim; ++c) fs.values(c, scores[static_cast<std::size_t>(c)], pred);
    }
}

MnistForwardResult run_mnist_forward_random_weights(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& p,
    int M,
    std::uint64_t seed,
    int mpi_rank,
    int mpi_size) {

    auto t0 = std::chrono::steady_clock::now();
    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (p.input_dim != ds.rows * ds.cols) {
        throw std::runtime_error("network input_dim must match MNIST rows*cols");
    }
    const auto weights = init_random_weights(p, seed + 7777ULL);

    std::size_t local_count = 0;
    std::size_t local_correct = 0;

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < ds.images.size(); idx += static_cast<std::size_t>(mpi_size)) {
        std::vector<double> mean_x;
        simulate_image_reset_sampling(ds.images[idx], p, weights, M, seed + 100000ULL + idx, mean_x);
        const int pred = predict_class(mean_x, weights, nullptr);
        if (pred == static_cast<int>(ds.labels[idx])) ++local_correct;
        ++local_count;
    }

    std::size_t global_count = local_count;
    std::size_t global_correct = local_correct;
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        unsigned long long lc = static_cast<unsigned long long>(local_count);
        unsigned long long gc = 0;
        unsigned long long lcor = static_cast<unsigned long long>(local_correct);
        unsigned long long gcor = 0;
        MPI_Reduce(&lc, &gc, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&lcor, &gcor, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
        global_count = static_cast<std::size_t>(gc);
        global_correct = static_cast<std::size_t>(gcor);
    }
#endif

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    MnistForwardResult res;
    res.count = global_count;
    res.correct = global_correct;
    res.accuracy = global_count ? static_cast<double>(global_correct) / static_cast<double>(global_count) : 0.0;
    res.elapsed_sec = elapsed;

    if (mpi_rank == 0) {
        CsvWriter csv(out_dir / "mnist_forward_random_weights_summary.csv");
        csv.row({"count", "correct", "accuracy", "elapsed_sec", "M", "num_neurons", "input_dim", "output_dim", "dt", "tf", "Nt"});
        csv.values(res.count, res.correct, res.accuracy, res.elapsed_sec, M, p.num_neurons, p.input_dim, p.output_dim, p.dt, p.tf, p.nt());
    }
    return res;
}

} // namespace thermo
