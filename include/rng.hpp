#pragma once

#include <cstdint>
#include <random>

namespace thermo {

inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

class GaussianRng {
public:
    explicit GaussianRng(std::uint64_t seed)
        : engine_(splitmix64(seed)), normal_(0.0, 1.0) {}

    double normal() { return normal_(engine_); }

private:
    std::mt19937_64 engine_;
    std::normal_distribution<double> normal_;
};

inline std::uint64_t make_seed(std::uint64_t base, int rank, int thread, int input_id, int replica_block, int stream_tag) {
    std::uint64_t x = base;
    x ^= 0x9e3779b97f4a7c15ULL + static_cast<std::uint64_t>(rank + 1) * 0x100000001b3ULL;
    x ^= static_cast<std::uint64_t>(thread + 1) * 0xbf58476d1ce4e5b9ULL;
    x ^= static_cast<std::uint64_t>(input_id + 1) * 0x94d049bb133111ebULL;
    x ^= static_cast<std::uint64_t>(replica_block + 1) * 0xd6e8feb86659fd93ULL;
    x ^= static_cast<std::uint64_t>(stream_tag + 1) * 0xa5a5a5a5a5a5a5a5ULL;
    return splitmix64(x);
}

} // namespace thermo
