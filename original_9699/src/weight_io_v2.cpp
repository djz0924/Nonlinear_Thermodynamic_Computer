#include "weight_io_v2.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace thermo {
namespace {

template <typename T>
void read_binary(std::ifstream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("Unexpected EOF in thermodynamic weight file");
}

void read_double_vector(std::ifstream& in, std::vector<double>& values) {
    std::uint64_t count = 0;
    read_binary(in, count);
    values.resize(static_cast<std::size_t>(count));
    if (count > 0) {
        in.read(
            reinterpret_cast<char*>(values.data()),
            static_cast<std::streamsize>(count * sizeof(double)));
        if (!in) throw std::runtime_error("Unexpected EOF while reading weight vector");
    }
}

} // namespace

ThermoWeights load_thermo_weights_binary_v2(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open weight file: " + path.string());

    char magic[16] = {};
    in.read(magic, sizeof(magic));
    const char expected[16] = {
        'T','H','E','R','M','O','_','W','G','T','_','V','1','\0','\0','\0'};
    if (!in || std::memcmp(magic, expected, sizeof(magic)) != 0) {
        throw std::runtime_error("Invalid THERMO_WGT_V1 file: " + path.string());
    }

    std::int64_t N = 0;
    std::int64_t D = 0;
    std::int64_t C = 0;
    read_binary(in, N);
    read_binary(in, D);
    read_binary(in, C);
    if (N <= 0 || D <= 0 || C <= 0) {
        throw std::runtime_error("Invalid dimensions in weight file: " + path.string());
    }

    ThermoWeights w;
    w.num_neurons = static_cast<int>(N);
    w.input_dim = static_cast<int>(D);
    w.output_dim = static_cast<int>(C);
    read_double_vector(in, w.W);
    read_double_vector(in, w.K);
    read_double_vector(in, w.b);
    read_double_vector(in, w.Fout);
    read_double_vector(in, w.gout);

    if (w.W.size() != static_cast<std::size_t>(w.num_neurons) * w.num_neurons ||
        w.K.size() != static_cast<std::size_t>(w.num_neurons) * w.input_dim ||
        w.b.size() != static_cast<std::size_t>(w.num_neurons) ||
        w.Fout.size() != static_cast<std::size_t>(w.output_dim) * w.num_neurons ||
        w.gout.size() != static_cast<std::size_t>(w.output_dim)) {
        throw std::runtime_error("Weight array sizes are inconsistent: " + path.string());
    }
    return w;
}

} // namespace thermo
