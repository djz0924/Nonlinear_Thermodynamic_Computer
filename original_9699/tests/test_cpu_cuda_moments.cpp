#include "moment_statistics.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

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
    w.W[1] = 0.02;
    w.W[2] = -0.01;
    w.K = {0.05, -0.02, 0.03, 0.01};
    return w;
}

bool close_vectors(const std::vector<double>& a, const std::vector<double>& b, double tolerance) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::abs(a[i] - b[i]) > tolerance) {
            std::cerr << "Mismatch at " << i << ": " << a[i] << " vs " << b[i] << '\n';
            return false;
        }
    }
    return true;
}

} // namespace

int main() {
    if (!thermo::moment_statistics_cuda_available()) {
        std::cout << "SKIP: no CUDA device available\n";
        return 0;
    }

    thermo::ThermoNetworkParams p;
    p.num_neurons = 2;
    p.input_dim = 2;
    p.output_dim = 2;
    p.J2 = 1.0;
    p.J4 = 1.0;
    p.mu = 1.0;
    p.kBT = 0.1;
    p.dt = 0.01;
    p.tf = 0.1;
    p.use_clip = false;
    auto w = make_weights(p);
    const std::vector<double> input{0.25, 0.75};

    // Different RNG engines are used on CPU and CUDA, so this is a statistical
    // agreement test rather than bitwise equality.
    const auto cpu = thermo::simulate_moment_statistics_cpu(input, p, w, 8192, 987654ULL);
    const auto gpu = thermo::simulate_moment_statistics_cuda(input, p, w, 8192, 987654ULL);
    if (!close_vectors(cpu.ex1, gpu.ex1, 0.03) ||
        !close_vectors(cpu.ex2, gpu.ex2, 0.03) ||
        !close_vectors(cpu.ex4, gpu.ex4, 0.08)) {
        return 1;
    }
    return 0;
}
