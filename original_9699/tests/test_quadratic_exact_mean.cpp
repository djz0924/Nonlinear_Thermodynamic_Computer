#include "thermo_params.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

int main() {
    const double I = 1.75;
    const double J2 = 0.8;
    const double mu = 1.2;
    const double tf = 0.7;
    const double expected = (I / (2.0 * J2)) * (1.0 - std::exp(-2.0 * mu * J2 * tf));
    const double actual = thermo::quadratic_exact_mean(I, J2, mu, tf);
    if (std::abs(actual - expected) > 1e-14) {
        std::cerr << "quadratic_exact_mean mismatch: " << actual << " vs " << expected << '\n';
        return 1;
    }
    bool threw = false;
    try {
        (void)thermo::quadratic_exact_mean(I, 0.0, mu, tf);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    if (!threw) {
        std::cerr << "Expected J2<=0 to throw\n";
        return 1;
    }
    return 0;
}
