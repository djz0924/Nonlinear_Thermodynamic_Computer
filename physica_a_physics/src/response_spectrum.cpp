#include "response_spectrum.hpp"

#include "csv_writer.hpp"
#include "mnist_loader.hpp"
#include "thermo_cuda.hpp"
#include "thermo_network.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if THERMO_USE_MPI
#include <mpi.h>
#endif

namespace thermo {
namespace {

std::string trim_copy(std::string s) {
    auto not_space = [](unsigned char c) { return !std::isspace(c); };
    s.erase(s.begin(), std::find_if(s.begin(), s.end(), not_space));
    s.erase(std::find_if(s.rbegin(), s.rend(), not_space).base(), s.end());
    return s;
}

std::vector<std::string> split_nonempty(const std::string& s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, sep)) {
        item = trim_copy(item);
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

std::vector<std::filesystem::path> parse_weights_list(const std::string& weights_list) {
    auto parts = split_nonempty(weights_list, ',');
    if (parts.empty()) throw std::runtime_error("--weights-list must contain at least one weight file");
    std::vector<std::filesystem::path> paths;
    paths.reserve(parts.size());
    for (const auto& p : parts) paths.emplace_back(p);
    return paths;
}

std::vector<ResponseCondition> parse_conditions(const std::string& spec, const ThermoNetworkParams& base) {
    std::vector<ResponseCondition> conditions;
    if (trim_copy(spec).empty()) {
        conditions.push_back(ResponseCondition{base.kBT, base.tf, base.J4});
        return conditions;
    }

    for (const std::string& block_raw : split_nonempty(spec, ';')) {
        ResponseCondition c{base.kBT, base.tf, base.J4};
        for (const std::string& kv_raw : split_nonempty(block_raw, ',')) {
            const auto eq = kv_raw.find('=');
            if (eq == std::string::npos) {
                throw std::runtime_error("Bad --conditions entry, expected key=value: " + kv_raw);
            }
            const std::string key = trim_copy(kv_raw.substr(0, eq));
            const double val = std::stod(trim_copy(kv_raw.substr(eq + 1)));
            if (key == "kBT" || key == "T" || key == "temp") c.kBT = val;
            else if (key == "tf" || key == "t_f") c.tf = val;
            else if (key == "J4" || key == "j4") c.J4 = val;
            else throw std::runtime_error("Unknown condition key in --conditions: " + key);
        }
        conditions.push_back(c);
    }
    if (conditions.empty()) conditions.push_back(ResponseCondition{base.kBT, base.tf, base.J4});
    return conditions;
}

void reduce_sum_double_vector_to_root_local(std::vector<double>& v, int mpi_rank, int mpi_size) {
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        std::vector<double> tmp;
        if (mpi_rank == 0) tmp.assign(v.size(), 0.0);
        MPI_Reduce(v.data(), mpi_rank == 0 ? tmp.data() : nullptr,
                   static_cast<int>(v.size()), MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        if (mpi_rank == 0) v.swap(tmp);
    }
#else
    (void)mpi_rank; (void)mpi_size;
#endif
}

void reduce_sum_int_vector_to_root_local(std::vector<int>& v, int mpi_rank, int mpi_size) {
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        std::vector<int> tmp;
        if (mpi_rank == 0) tmp.assign(v.size(), 0);
        MPI_Reduce(v.data(), mpi_rank == 0 ? tmp.data() : nullptr,
                   static_cast<int>(v.size()), MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        if (mpi_rank == 0) v.swap(tmp);
    }
#else
    (void)mpi_rank; (void)mpi_size;
#endif
}

struct InputNormalizer {
    std::string mode = "none";
    std::vector<double> mean;
    std::vector<double> std;
};

InputNormalizer compute_zscore_normalizer(const MnistDataset& ds) {
    if (ds.images.empty()) throw std::runtime_error("Cannot compute input normalizer for empty dataset");
    const std::size_t D = ds.images[0].size();
    InputNormalizer n;
    n.mode = "zscore";
    n.mean.assign(D, 0.0);
    n.std.assign(D, 0.0);

    for (const auto& x : ds.images) {
        if (x.size() != D) throw std::runtime_error("Inconsistent input dimensions while computing normalizer");
        for (std::size_t j = 0; j < D; ++j) n.mean[j] += x[j];
    }
    const double invS = 1.0 / static_cast<double>(ds.images.size());
    for (double& v : n.mean) v *= invS;

    for (const auto& x : ds.images) {
        for (std::size_t j = 0; j < D; ++j) {
            const double d = x[j] - n.mean[j];
            n.std[j] += d * d;
        }
    }
    for (double& v : n.std) {
        v = std::sqrt(v * invS);
        if (v < 1.0e-12) v = 1.0;
    }
    return n;
}

void save_input_normalizer(const std::filesystem::path& path, const InputNormalizer& n) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open input normalizer for writing: " + path.string());
    out << std::setprecision(17);
    out << "index,mean,std\n";
    for (std::size_t i = 0; i < n.mean.size(); ++i) {
        out << i << ',' << n.mean[i] << ',' << n.std[i] << '\n';
    }
}

InputNormalizer load_input_normalizer(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open input normalizer: " + path.string());
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("Empty input normalizer file: " + path.string());
    InputNormalizer n;
    n.mode = "zscore";
    while (std::getline(in, line)) {
        if (trim_copy(line).empty()) continue;
        std::stringstream ss(line);
        std::string idx_s, mean_s, std_s;
        if (!std::getline(ss, idx_s, ',') || !std::getline(ss, mean_s, ',') || !std::getline(ss, std_s, ',')) {
            throw std::runtime_error("Bad input normalizer row: " + line);
        }
        n.mean.push_back(std::stod(mean_s));
        double st = std::stod(std_s);
        if (st < 1.0e-12) st = 1.0;
        n.std.push_back(st);
    }
    if (n.mean.empty() || n.mean.size() != n.std.size()) throw std::runtime_error("Bad input normalizer shape");
    return n;
}

void apply_input_normalizer(MnistDataset& ds, const InputNormalizer& n) {
    if (n.mode == "none") return;
    if (ds.images.empty()) return;
    const std::size_t D = ds.images[0].size();
    if (n.mean.size() != D || n.std.size() != D) {
        throw std::runtime_error("Input normalizer dimension does not match dataset input dimension");
    }
    for (auto& x : ds.images) {
        if (x.size() != D) throw std::runtime_error("Inconsistent input dimensions while applying normalizer");
        for (std::size_t j = 0; j < D; ++j) x[j] = (x[j] - n.mean[j]) / n.std[j];
    }
}

InputNormalizer prepare_input_normalization(
    MnistDataset& ds,
    const std::string& input_normalize_raw,
    const std::filesystem::path& normalizer_in,
    const std::filesystem::path& normalizer_out,
    const std::filesystem::path& out_dir,
    int mpi_rank) {

    std::string mode = input_normalize_raw.empty() ? "none" : input_normalize_raw;
    mode = trim_copy(mode);
    if (mode == "none" || mode == "image01") {
        // image01 is an explicit no-op for IDX images that are already in [0,1].
        return InputNormalizer{"none", {}, {}};
    }
    if (mode != "zscore") {
        throw std::runtime_error("Unsupported --input-normalize mode: " + mode + " (supported: none,image01,zscore)");
    }

    InputNormalizer n;
    if (!normalizer_in.empty()) {
        n = load_input_normalizer(normalizer_in);
    } else {
        n = compute_zscore_normalizer(ds);
        if (mpi_rank == 0) {
            std::filesystem::create_directories(out_dir);
            const auto out_path = normalizer_out.empty() ? (out_dir / "input_normalizer.csv") : normalizer_out;
            save_input_normalizer(out_path, n);
        }
    }
    apply_input_normalizer(ds, n);
    return n;
}

std::vector<ThermoWeights> load_and_check_weights(
    const std::vector<std::filesystem::path>& paths,
    const ThermoNetworkParams& p) {
    std::vector<ThermoWeights> reservoirs;
    reservoirs.reserve(paths.size());
    for (const auto& path : paths) {
        ThermoWeights w = load_thermo_weights_binary(path);
        if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
            throw std::runtime_error("Reservoir weight shape does not match current network parameters: " + path.string());
        }
        reservoirs.push_back(std::move(w));
    }
    return reservoirs;
}

FeatureExtractResult run_response_spectrum_impl(
    const std::filesystem::path& out_dir,
    MnistDataset ds,
    const std::string& data_format,
    const std::string& data_source,
    const ThermoNetworkParams& base_params,
    int M,
    std::uint64_t seed,
    const std::string& weights_list,
    const std::string& conditions_spec,
    const std::string& input_normalize,
    const std::filesystem::path& normalizer_in,
    const std::filesystem::path& normalizer_out,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    auto t0 = std::chrono::steady_clock::now();
    if (ds.images.empty()) throw std::runtime_error("Empty dataset for response spectrum extraction");
    if (base_params.input_dim != static_cast<int>(ds.images[0].size())) {
        throw std::runtime_error("network input_dim must match dataset input dimension");
    }

    prepare_input_normalization(ds, input_normalize, normalizer_in, normalizer_out, out_dir, mpi_rank);

    const auto weight_paths = parse_weights_list(weights_list);
    const auto reservoirs = load_and_check_weights(weight_paths, base_params);
    const auto conditions = parse_conditions(conditions_spec, base_params);

    if (backend == "cuda") thermo_cuda_set_device_for_rank(mpi_rank);
    else if (backend != "cpu") throw std::runtime_error("Unknown --backend: " + backend);

    const std::size_t S = ds.images.size();
    const int N = base_params.num_neurons;
    const int R = static_cast<int>(reservoirs.size());
    const int C = static_cast<int>(conditions.size());
    const int block_dim = 3 * N;
    const int Dfeat = block_dim * R * C;

    const bool p1c_diag = base_params.p1c_moment_diagnostics;
    if (p1c_diag && backend != "cuda")
        throw std::runtime_error("--moment-diagnostics currently supports --backend cuda only");
    std::vector<double> p1c_ex3(p1c_diag ? S * static_cast<std::size_t>(R*C*N) : 0, 0.0);
    std::vector<double> p1c_clip(p1c_diag ? S * static_cast<std::size_t>(R*C) : 0, 0.0);
    std::vector<double> features(S * static_cast<std::size_t>(Dfeat), 0.0);
    std::vector<int> flags(S, 0);

    for (std::size_t idx = static_cast<std::size_t>(mpi_rank); idx < S; idx += static_cast<std::size_t>(mpi_size)) {
        const std::size_t row = idx * static_cast<std::size_t>(Dfeat);
        int block = 0;
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                ThermoNetworkParams p = base_params;
                p.kBT = conditions[static_cast<std::size_t>(c)].kBT;
                p.tf = conditions[static_cast<std::size_t>(c)].tf;
                p.J4 = conditions[static_cast<std::size_t>(c)].J4;

                std::vector<double> ex1, ex2, ex3, ex4;
                std::uint64_t p1c_hits = 0;
                const std::uint64_t local_seed = seed + 2700000ULL
                    + static_cast<std::uint64_t>(idx)
                    + 1000003ULL * static_cast<std::uint64_t>(r)
                    + 10007ULL * static_cast<std::uint64_t>(c);
                if (backend == "cuda") {
                    if (p1c_diag) {
                        simulate_image_reset_sampling_diagnostics_cuda(ds.images[idx], p, reservoirs[static_cast<std::size_t>(r)], M, local_seed, ex1, ex2, ex3, ex4, p1c_hits);
                    } else {
                        simulate_image_reset_sampling_energy_cuda(ds.images[idx], p, reservoirs[static_cast<std::size_t>(r)], M, local_seed, ex1, ex2, ex4);
                    }
                } else {
                    simulate_image_reset_sampling_energy(ds.images[idx], p, reservoirs[static_cast<std::size_t>(r)], M, local_seed, ex1, ex2, ex4);
                }

                const std::size_t off = row + static_cast<std::size_t>(block) * static_cast<std::size_t>(block_dim);
                for (int d = 0; d < N; ++d) {
                    features[off + static_cast<std::size_t>(d)] = ex1[static_cast<std::size_t>(d)];
                    features[off + static_cast<std::size_t>(N + d)] = ex2[static_cast<std::size_t>(d)];
                    features[off + static_cast<std::size_t>(2 * N + d)] = ex4[static_cast<std::size_t>(d)];
                }
                if (p1c_diag) {
                    const std::size_t p3 = (idx * static_cast<std::size_t>(R*C) + static_cast<std::size_t>(block)) * static_cast<std::size_t>(N);
                    for (int d = 0; d < N; ++d) p1c_ex3[p3 + static_cast<std::size_t>(d)] = ex3[static_cast<std::size_t>(d)];
                    p1c_clip[idx * static_cast<std::size_t>(R*C) + static_cast<std::size_t>(block)] = static_cast<double>(p1c_hits);
                }
                ++block;
            }
        }
        flags[idx] = 1;
    }

    reduce_sum_double_vector_to_root_local(features, mpi_rank, mpi_size);
    if (p1c_diag) {
        reduce_sum_double_vector_to_root_local(p1c_ex3, mpi_rank, mpi_size);
        // Counts are exactly representable in double for this study (<= 2^53).
        reduce_sum_double_vector_to_root_local(p1c_clip, mpi_rank, mpi_size);
    }
    reduce_sum_int_vector_to_root_local(flags, mpi_rank, mpi_size);

    auto t1 = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t1 - t0).count();

    if (mpi_rank == 0) {
        std::filesystem::create_directories(out_dir);
        for (std::size_t i = 0; i < S; ++i) {
            if (flags[i] != 1) throw std::runtime_error("MPI response spectrum extraction did not fill every sample exactly once");
        }

        std::ofstream out(out_dir / "features.csv");
        if (!out) throw std::runtime_error("Cannot open response-spectrum features.csv for writing");
        out << std::setprecision(17);
        out << "index,label";
        for (int d = 0; d < Dfeat; ++d) out << ",f" << d;
        out << '\n';
        for (std::size_t i = 0; i < S; ++i) {
            out << i << ',' << static_cast<int>(ds.labels[i]);
            const std::size_t row = i * static_cast<std::size_t>(Dfeat);
            for (int d = 0; d < Dfeat; ++d) out << ',' << features[row + static_cast<std::size_t>(d)];
            out << '\n';
        }

        if (p1c_diag) {
            std::ofstream mo(out_dir / "moment_diagnostics.csv");
            std::ofstream co(out_dir / "clipping_diagnostics.csv");
            if (!mo || !co) throw std::runtime_error("Cannot open P1-C diagnostic CSVs");
            mo << std::setprecision(17);
            co << std::setprecision(17);
            mo << "index,label,reservoir,condition,neuron,m1,m2,m3,m4,variance,kappa3,kappa4,R4\n";
            co << "index,reservoir,condition,J4,kBT,clip_enabled,clip_x,clip_hits,total_updates,clip_fraction\n";
            for (std::size_t idx = 0; idx < S; ++idx) {
                for (int r = 0; r < R; ++r) {
                    for (int c = 0; c < C; ++c) {
                        const int block = r*C+c;
                        const std::size_t fbase = idx*static_cast<std::size_t>(Dfeat) + static_cast<std::size_t>(block)*static_cast<std::size_t>(block_dim);
                        const std::size_t tbase = (idx*static_cast<std::size_t>(R*C)+static_cast<std::size_t>(block))*static_cast<std::size_t>(N);
                        const double hits = p1c_clip[idx*static_cast<std::size_t>(R*C)+static_cast<std::size_t>(block)];
                        ThermoNetworkParams p_count = base_params;
                        p_count.tf = conditions[static_cast<std::size_t>(c)].tf;
                        const double total = static_cast<double>(M)*static_cast<double>(N)*static_cast<double>(p_count.nt());
                        co << idx << ',' << r << ',' << c << ',' << conditions[static_cast<std::size_t>(c)].J4 << ','
                           << conditions[static_cast<std::size_t>(c)].kBT << ',' << (base_params.use_clip?1:0) << ',' << base_params.clip_x << ','
                           << static_cast<unsigned long long>(hits) << ',' << static_cast<unsigned long long>(total) << ',' << hits/total << '\n';
                        for (int d = 0; d < N; ++d) {
                            const std::size_t di = static_cast<std::size_t>(d);
                            const double m1=features[fbase+di];
                            const double m2=features[fbase+static_cast<std::size_t>(N)+di];
                            const double m3=p1c_ex3[tbase+di];
                            const double m4=features[fbase+2*static_cast<std::size_t>(N)+di];
                            const double v=m2-m1*m1;
                            const double k3=m3-3*m2*m1+2*m1*m1*m1;
                            const double k4=m4-4*m3*m1-3*m2*m2+12*m2*m1*m1-6*m1*m1*m1*m1;
                            const double r4=m4-(m1*m1*m1*m1+6*m1*m1*v+3*v*v);
                            mo << idx << ',' << static_cast<int>(ds.labels[idx]) << ',' << r << ',' << c << ',' << d << ','
                               << m1 << ',' << m2 << ',' << m3 << ',' << m4 << ',' << v << ',' << k3 << ',' << k4 << ',' << r4 << '\n';
                        }
                    }
                }
            }
        }

        CsvWriter summary(out_dir / "response_spectrum_summary.csv");
        summary.row({"count", "feature_dim", "block_dim", "num_neurons", "num_reservoirs", "num_conditions", "M", "input_dim", "output_dim", "J2", "mu", "dt", "backend", "data_format", "data_source", "input_normalize", "elapsed_sec", "feature_type"});
        summary.values(S, Dfeat, block_dim, N, R, C, M, base_params.input_dim, base_params.output_dim, base_params.J2, base_params.mu, base_params.dt, backend, data_format, data_source, input_normalize, elapsed, "response_spectrum_ex1_ex2_ex4");

        std::ofstream manifest(out_dir / "response_spectrum_manifest.csv");
        if (!manifest) throw std::runtime_error("Cannot open response_spectrum_manifest.csv for writing");
        manifest << "block,reservoir,condition,weights_file,kBT,tf,J4,feature_start,feature_end\n";
        int block = 0;
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                const int start = block * block_dim;
                const int end = start + block_dim - 1;
                manifest << block << ',' << r << ',' << c << ','
                         << '"' << weight_paths[static_cast<std::size_t>(r)].string() << '"' << ','
                         << conditions[static_cast<std::size_t>(c)].kBT << ','
                         << conditions[static_cast<std::size_t>(c)].tf << ','
                         << conditions[static_cast<std::size_t>(c)].J4 << ','
                         << start << ',' << end << '\n';
                ++block;
            }
        }
    }

    FeatureExtractResult res;
    res.count = S;
    res.elapsed_sec = elapsed;
    return res;
}

} // namespace

FeatureExtractResult run_mnist_extract_response_spectrum(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images,
    const ThermoNetworkParams& base_params,
    int M,
    std::uint64_t seed,
    const std::string& weights_list,
    const std::string& conditions_spec,
    const std::string& input_normalize,
    const std::filesystem::path& normalizer_in,
    const std::filesystem::path& normalizer_out,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    MnistDataset ds = load_mnist_idx(images_path, labels_path, max_images);
    if (base_params.input_dim != ds.rows * ds.cols) throw std::runtime_error("network input_dim must match MNIST rows*cols");
    return run_response_spectrum_impl(out_dir, std::move(ds), "idx", images_path.string(), base_params, M, seed,
                                      weights_list, conditions_spec, input_normalize, normalizer_in, normalizer_out,
                                      backend, mpi_rank, mpi_size);
}

FeatureExtractResult run_csv_extract_response_spectrum(
    const std::filesystem::path& out_dir,
    const std::filesystem::path& csv_input,
    const std::filesystem::path& csv_labels,
    std::size_t max_samples,
    double csv_scale,
    const ThermoNetworkParams& base_params,
    int M,
    std::uint64_t seed,
    const std::string& weights_list,
    const std::string& conditions_spec,
    const std::string& input_normalize,
    const std::filesystem::path& normalizer_in,
    const std::filesystem::path& normalizer_out,
    const std::string& backend,
    int mpi_rank,
    int mpi_size) {

    MnistDataset ds = load_csv_dataset(csv_input, csv_labels, max_samples, csv_scale);
    if (ds.images.empty()) throw std::runtime_error("Empty CSV dataset");
    return run_response_spectrum_impl(out_dir, std::move(ds), "csv", csv_input.string(), base_params, M, seed,
                                      weights_list, conditions_spec, input_normalize, normalizer_in, normalizer_out,
                                      backend, mpi_rank, mpi_size);
}

} // namespace thermo
