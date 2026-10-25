#include "moment_statistics.hpp"

#include <cmath>
#include <iostream>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

thermo::ThermoWeights make_weights(const thermo::ThermoNetworkParams& p) {
    thermo::ThermoWeights w;
    w.num_neurons = p.num_neurons;
    w.input_dim = p.input_dim;
    w.output_dim = p.output_dim;
    w.W.assign(static_cast<std::size_t>(p.num_neurons) * p.num_neurons, 0.0);
    w.K.assign(static_cast<std::size_t>(p.num_neurons) * p.input_dim, 0.0);
    w.b.assign(static_cast<std::size_t>(p.num_neurons), 0.0);
    w.Fout.assign(static_cast<std::size_t>(p.output_dim) * p.num_neurons, 0.0);
    w.gout.assign(static_cast<std::size_t>(p.output_dim), 0.0);
    for (int i = 0; i < p.num_neurons; ++i) {
        w.b[static_cast<std::size_t>(i)] = 0.01 * (i - 1);
        for (int j = 0; j < p.num_neurons; ++j) {
            if (i != j) w.W[static_cast<std::size_t>(i) * p.num_neurons + j] = 0.005 * (i + j + 1);
        }
        for (int k = 0; k < p.input_dim; ++k) {
            w.K[static_cast<std::size_t>(i) * p.input_dim + k] = 0.02 * (i + 1) * (k + 1);
        }
    }
    return w;
}

bool equal(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

} // namespace

int main() {
    thermo::ThermoNetworkParams p;
    p.num_neurons = 4;
    p.input_dim = 3;
    p.output_dim = 2;
    p.J2 = 1.0;
    p.J4 = 0.5;
    p.mu = 1.0;
    p.kBT = 0.1;
    p.dt = 0.01;
    p.tf = 0.2;
    p.use_clip = true;
    p.clip_x = 4.0;
    auto w = make_weights(p);
    const std::vector<double> input{0.2, 0.4, 0.8};

#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    const auto one = thermo::simulate_moment_statistics_cpu(input, p, w, 64, 1234567ULL);
#ifdef _OPENMP
    omp_set_num_threads(4);
#endif
    const auto four = thermo::simulate_moment_statistics_cpu(input, p, w, 64, 1234567ULL);

    if (!equal(one.ex1, four.ex1) || !equal(one.ex2, four.ex2) ||
        !equal(one.ex3, four.ex3) || !equal(one.ex4, four.ex4) ||
        one.clip_events != four.clip_events ||
        one.max_abs_pre_boundary != four.max_abs_pre_boundary) {
        std::cerr << "CPU moment statistics changed with OpenMP thread count\n";
        return 1;
    }
    return 0;
}
