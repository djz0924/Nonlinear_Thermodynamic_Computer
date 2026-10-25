#include "moment_statistics.hpp"

#include "rng.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace thermo {
namespace {

void validate_inputs(
    const std::vector<double>& input,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M) {
    if (M <= 0) throw std::runtime_error("M must be positive");
    if (p.num_neurons <= 0 || p.input_dim <= 0) {
        throw std::runtime_error("Invalid network dimensions");
    }
    if (static_cast<int>(input.size()) != p.input_dim) {
        throw std::runtime_error("input size does not match input_dim");
    }
    if (w.num_neurons != p.num_neurons ||
        w.input_dim != p.input_dim ||
        w.output_dim != p.output_dim) {
        throw std::runtime_error("weights shape does not match network parameters");
    }
    if (w.W.size() != static_cast<std::size_t>(p.num_neurons) * p.num_neurons ||
        w.K.size() != static_cast<std::size_t>(p.num_neurons) * p.input_dim ||
        w.b.size() != static_cast<std::size_t>(p.num_neurons)) {
        throw std::runtime_error("weight arrays have invalid sizes");
    }
    if (p.use_clip && !(p.clip_x > 0.0)) {
        throw std::runtime_error("clip_x must be positive when hard clipping is enabled");
    }
}

std::vector<double> compute_input_field(
    const std::vector<double>& input,
    const ThermoNetworkParams& p,
    const ThermoWeights& w) {
    const int N = p.num_neurons;
    const int D = p.input_dim;
    std::vector<double> h(static_cast<std::size_t>(N), 0.0);

#pragma omp parallel for schedule(static)
    for (int i = 0; i < N; ++i) {
        double value = w.b[static_cast<std::size_t>(i)];
        const std::size_t row = static_cast<std::size_t>(i) * D;
        for (int k = 0; k < D; ++k) {
            value += w.K[row + static_cast<std::size_t>(k)] *
                     input[static_cast<std::size_t>(k)];
        }
        h[static_cast<std::size_t>(i)] = value;
    }
    return h;
}

inline double apply_boundary(
    double value,
    const ThermoNetworkParams& p,
    std::uint64_t& clip_events) {
    if (!p.use_clip) return value;
    if (value > p.clip_x) {
        ++clip_events;
        return p.clip_x;
    }
    if (value < -p.clip_x) {
        ++clip_events;
        return -p.clip_x;
    }
    return value;
}

} // namespace

MomentBasis parse_moment_basis(const std::string& text) {
    if (text == "raw1" || text == "m1") return MomentBasis::Raw1;
    if (text == "raw12" || text == "m1_m2") return MomentBasis::Raw12;
    if (text == "raw124" || text == "m1_m2_m4") return MomentBasis::Raw124;
    if (text == "central124" || text == "mean_var_mu4") {
        return MomentBasis::Central124;
    }
    if (text == "shape" || text == "mean_var_kurtosis") {
        return MomentBasis::Shape;
    }
    throw std::runtime_error(
        "Unknown moment basis: " + text +
        " (expected raw1, raw12, raw124, central124, or shape)");
}

std::string moment_basis_name(MomentBasis basis) {
    switch (basis) {
        case MomentBasis::Raw1: return "raw1";
        case MomentBasis::Raw12: return "raw12";
        case MomentBasis::Raw124: return "raw124";
        case MomentBasis::Central124: return "central124";
        case MomentBasis::Shape: return "shape";
    }
    throw std::runtime_error("Unhandled MomentBasis value");
}

int moment_basis_channels(MomentBasis basis) {
    return basis == MomentBasis::Raw1 ? 1 :
           basis == MomentBasis::Raw12 ? 2 : 3;
}

MomentStatistics simulate_moment_statistics_cpu(
    const std::vector<double>& input,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed) {
    validate_inputs(input, p, w, M);

    const int N = p.num_neurons;
    const int Nt = p.nt();
    const std::vector<double> h = compute_input_field(input, p, w);

    // Store the final state for every replica and reduce in replica order.
    // This makes results independent of OpenMP thread scheduling and count.
    std::vector<double> final_samples(
        static_cast<std::size_t>(M) * static_cast<std::size_t>(N), 0.0);
    std::vector<std::uint64_t> replica_clip_events(
        static_cast<std::size_t>(M), 0);
    std::vector<double> replica_max_pre(
        static_cast<std::size_t>(M), 0.0);

#pragma omp parallel for schedule(static)
    for (int m = 0; m < M; ++m) {
        std::vector<double> x(static_cast<std::size_t>(N), p.x0);
        std::vector<double> x_next(static_cast<std::size_t>(N), p.x0);
        GaussianRng rng(make_seed(
            seed,
            0,
            m,
            0,
            0,
            910));

        std::uint64_t local_clips = 0;
        double local_max_pre = 0.0;

        for (int n = 0; n < Nt; ++n) {
            for (int i = 0; i < N; ++i) {
                const std::size_t row = static_cast<std::size_t>(i) * N;
                double coupling = 0.0;
                for (int j = 0; j < N; ++j) {
                    coupling += w.W[row + static_cast<std::size_t>(j)] *
                                x[static_cast<std::size_t>(j)];
                }

                const double xi = p.use_clip
                                      ? std::max(-p.clip_x,
                                                 std::min(p.clip_x,
                                                          x[static_cast<std::size_t>(i)]))
                                      : x[static_cast<std::size_t>(i)];
                const double drift =
                    -2.0 * p.J2 * xi -
                    4.0 * p.J4 * xi * xi * xi +
                    h[static_cast<std::size_t>(i)] + coupling;
                const double pre_boundary =
                    x[static_cast<std::size_t>(i)] +
                    p.drift_scale() * drift +
                    p.noise_scale() * rng.normal();
                local_max_pre = std::max(local_max_pre, std::abs(pre_boundary));
                x_next[static_cast<std::size_t>(i)] =
                    apply_boundary(pre_boundary, p, local_clips);
            }
            x.swap(x_next);
        }

        const std::size_t offset = static_cast<std::size_t>(m) * N;
        std::copy(x.begin(), x.end(), final_samples.begin() + offset);
        replica_clip_events[static_cast<std::size_t>(m)] = local_clips;
        replica_max_pre[static_cast<std::size_t>(m)] = local_max_pre;
    }

    MomentStatistics stats;
    stats.num_neurons = N;
    stats.replicas = M;
    stats.ex1.assign(static_cast<std::size_t>(N), 0.0);
    stats.ex2.assign(static_cast<std::size_t>(N), 0.0);
    stats.ex3.assign(static_cast<std::size_t>(N), 0.0);
    stats.ex4.assign(static_cast<std::size_t>(N), 0.0);
    stats.total_updates =
        static_cast<std::uint64_t>(M) *
        static_cast<std::uint64_t>(N) *
        static_cast<std::uint64_t>(Nt);

    for (int m = 0; m < M; ++m) {
        stats.clip_events += replica_clip_events[static_cast<std::size_t>(m)];
        stats.max_abs_pre_boundary = std::max(
            stats.max_abs_pre_boundary,
            replica_max_pre[static_cast<std::size_t>(m)]);
        const std::size_t offset = static_cast<std::size_t>(m) * N;
        for (int i = 0; i < N; ++i) {
            const double x = final_samples[offset + static_cast<std::size_t>(i)];
            const double x2 = x * x;
            stats.ex1[static_cast<std::size_t>(i)] += x;
            stats.ex2[static_cast<std::size_t>(i)] += x2;
            stats.ex3[static_cast<std::size_t>(i)] += x2 * x;
            stats.ex4[static_cast<std::size_t>(i)] += x2 * x2;
            stats.max_abs_final = std::max(stats.max_abs_final, std::abs(x));
        }
    }

    const double invM = 1.0 / static_cast<double>(M);
    for (int i = 0; i < N; ++i) {
        stats.ex1[static_cast<std::size_t>(i)] *= invM;
        stats.ex2[static_cast<std::size_t>(i)] *= invM;
        stats.ex3[static_cast<std::size_t>(i)] *= invM;
        stats.ex4[static_cast<std::size_t>(i)] *= invM;
    }
    return stats;
}

std::vector<double> build_moment_features(
    const MomentStatistics& stats,
    MomentBasis basis,
    double epsilon) {
    if (stats.num_neurons <= 0 ||
        stats.ex1.size() != static_cast<std::size_t>(stats.num_neurons) ||
        stats.ex2.size() != static_cast<std::size_t>(stats.num_neurons) ||
        stats.ex3.size() != static_cast<std::size_t>(stats.num_neurons) ||
        stats.ex4.size() != static_cast<std::size_t>(stats.num_neurons)) {
        throw std::runtime_error("MomentStatistics has inconsistent dimensions");
    }

    const int N = stats.num_neurons;
    const int channels = moment_basis_channels(basis);
    std::vector<double> feature(
        static_cast<std::size_t>(channels) * static_cast<std::size_t>(N), 0.0);

    for (int i = 0; i < N; ++i) {
        const std::size_t idx = static_cast<std::size_t>(i);
        const double mean = stats.ex1[idx];
        feature[idx] = mean;

        if (basis == MomentBasis::Raw1) continue;

        if (basis == MomentBasis::Raw12 || basis == MomentBasis::Raw124) {
            feature[static_cast<std::size_t>(N) + idx] = stats.ex2[idx];
            if (basis == MomentBasis::Raw124) {
                feature[static_cast<std::size_t>(2 * N) + idx] = stats.ex4[idx];
            }
            continue;
        }

        const double ex2 = stats.ex2[idx];
        const double ex3 = stats.ex3[idx];
        const double ex4 = stats.ex4[idx];
        const double variance = std::max(0.0, ex2 - mean * mean);
        const double mu4 = std::max(
            0.0,
            ex4 - 4.0 * mean * ex3 +
                6.0 * mean * mean * ex2 -
                3.0 * mean * mean * mean * mean);

        feature[static_cast<std::size_t>(N) + idx] = variance;
        if (basis == MomentBasis::Central124) {
            feature[static_cast<std::size_t>(2 * N) + idx] = mu4;
        } else {
            feature[static_cast<std::size_t>(2 * N) + idx] =
                variance <= epsilon ? 0.0 : mu4 / (variance * variance) - 3.0;
        }
    }
    return feature;
}

} // namespace thermo
