#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace thermo {

struct SingleNeuronParams {
    double J2 = 1.0;
    double J4 = 1.0;
    double mu = 1.0;
    double kBT = 1.0;
    double dt = 1.0e-3;
    double tf = 1.0;
    double x0 = 0.0;
    bool use_clip = false;
    double clip_x = 4.0;

    int nt() const {
        const double nt_float = tf / dt;
        const int nt_int = static_cast<int>(std::llround(nt_float));
        if (std::abs(nt_int * dt - tf) > 1.0e-12) {
            throw std::runtime_error("tf/dt must be an integer. tf=" + std::to_string(tf) +
                                     ", dt=" + std::to_string(dt));
        }
        return nt_int;
    }

    double drift_scale() const { return mu * dt; }
    double noise_scale() const { return std::sqrt(2.0 * mu * kBT * dt); }
};

struct ThermoNetworkParams {
    bool p1c_moment_diagnostics = false; // P1C_DIAGNOSTICS_PATCH_V1

    int num_neurons = 32;
    int input_dim = 784;
    int output_dim = 10;
    double J2 = 1.0;
    double J4 = 1.0;
    double mu = 1.0;
    double kBT = 1.0;
    double dt = 1.0e-3;
    double tf = 1.0;
    double x0 = 0.0;
    bool use_clip = true;
    double clip_x = 4.0;

    int nt() const {
        const double nt_float = tf / dt;
        const int nt_int = static_cast<int>(std::llround(nt_float));
        if (std::abs(nt_int * dt - tf) > 1.0e-12) {
            throw std::runtime_error("tf/dt must be an integer. tf=" + std::to_string(tf) +
                                     ", dt=" + std::to_string(dt));
        }
        return nt_int;
    }

    double drift_scale() const { return mu * dt; }
    double noise_scale() const { return std::sqrt(2.0 * mu * kBT * dt); }
};

struct ThermoWeights {
    // Row-major arrays.
    // W[i * N + j]       : recurrent / inter-neuron coupling from x_j to x_i.
    // K[i * input_dim+k] : input coupling from image/input pixel k to neuron i.
    // b[i]               : bias field for neuron i.
    // Fout[c * N + i]    : linear readout from mean neuron feature i to class c.
    // gout[c]            : class bias.
    int num_neurons = 0;
    int input_dim = 0;
    int output_dim = 0;
    std::vector<double> W;
    std::vector<double> K;
    std::vector<double> b;
    std::vector<double> Fout;
    std::vector<double> gout;
};

inline double clip_value(double x, bool use_clip, double clip_x) {
    if (!use_clip) return x;
    return std::max(-clip_x, std::min(clip_x, x));
}

inline double single_force(double x, double I, const SingleNeuronParams& p) {
    const double xc = clip_value(x, p.use_clip, p.clip_x);
    return I - 2.0 * p.J2 * xc - 4.0 * p.J4 * xc * xc * xc;
}

inline double quadratic_exact_mean(double I, double J2, double mu, double tf) {
    if (J2 <= 0.0) throw std::runtime_error("J2 must be positive for quadratic exact mean.");
    return (I / (2.0 * J2)) * (1.0 - std::exp(-2.0 * mu * J2 * tf));
}

inline std::vector<double> linspace(double a, double b, int n) {
    if (n <= 0) return {};
    if (n == 1) return {a};
    std::vector<double> v(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        v[static_cast<std::size_t>(i)] = a + (b - a) * static_cast<double>(i) / static_cast<double>(n - 1);
    }
    return v;
}

inline std::vector<double> parse_dt_list(const std::string& text) {
    std::vector<double> out;
    std::size_t start = 0;
    while (start < text.size()) {
        std::size_t comma = text.find(',', start);
        const std::string item = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!item.empty()) {
            const double dt = std::stod(item);
            if (dt <= 0.0) throw std::runtime_error("All dt values must be positive.");
            out.push_back(dt);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    if (out.empty()) throw std::runtime_error("dt-list is empty.");
    return out;
}

} // namespace thermo
