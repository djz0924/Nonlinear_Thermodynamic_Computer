#include "moment_statistics.hpp"

#include <cmath>
#include <iostream>

int main() {
    thermo::MomentStatistics stats;
    stats.num_neurons = 1;
    stats.replicas = 4;
    // Distribution {-2,-1,1,2}: mean=0, ex2=2.5, ex3=0, ex4=8.5.
    stats.ex1 = {0.0};
    stats.ex2 = {2.5};
    stats.ex3 = {0.0};
    stats.ex4 = {8.5};

    const auto raw = thermo::build_moment_features(stats, thermo::MomentBasis::Raw124);
    const auto central = thermo::build_moment_features(stats, thermo::MomentBasis::Central124);
    const auto shape = thermo::build_moment_features(stats, thermo::MomentBasis::Shape);

    const double expected_excess = 8.5 / (2.5 * 2.5) - 3.0;
    const double tol = 1e-14;
    if (raw.size() != 3 ||
        std::abs(raw[0]) > tol ||
        std::abs(raw[1] - 2.5) > tol ||
        std::abs(raw[2] - 8.5) > tol ||
        std::abs(central[0]) > tol ||
        std::abs(central[1] - 2.5) > tol ||
        std::abs(central[2] - 8.5) > tol ||
        std::abs(shape[2] - expected_excess) > tol) {
        std::cerr << "Moment-basis conversion failed\n";
        return 1;
    }

    // Degenerate distributions have undefined kurtosis.  Paper-v2 uses a
    // stable zero-valued shape channel rather than creating an artificial -3.
    stats.ex1 = {1.0};
    stats.ex2 = {1.0};
    stats.ex3 = {1.0};
    stats.ex4 = {1.0};
    const auto degenerate = thermo::build_moment_features(stats, thermo::MomentBasis::Shape);
    if (degenerate[1] != 0.0 || degenerate[2] != 0.0) {
        std::cerr << "Degenerate shape handling failed\n";
        return 1;
    }
    return 0;
}
