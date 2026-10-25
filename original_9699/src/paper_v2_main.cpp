#include "mnist_loader.hpp"
#include "moment_statistics.hpp"
#include "weight_io_v2.hpp"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if THERMO_USE_MPI
#include <mpi.h>
#endif

namespace fs = std::filesystem;
using namespace thermo;

namespace {

struct Condition {
    double kBT = 0.1;
    double tf = 1.0;
    double J2 = 1.0;
    double J4 = 1.0;
};

struct Args {
    std::string mode = "extract-mnist";
    std::string backend = "cpu";
    fs::path out_dir = "outputs_paper_v2";
    fs::path images;
    fs::path labels;
    fs::path indices_in;
    std::string weights_list;
    std::string conditions;
    std::string moment_basis = "raw124";
    std::string boundary = "hard-clip";
    std::string seed_policy = "independent";

    int M = 128;
    int N = 256;
    int input_dim = 784;
    int output_dim = 10;
    int threads = 0;
    std::size_t max_samples = 0;
    std::uint64_t seed = 20260609ULL;

    double J2 = 1.0;
    double J4 = 1.0;
    double mu = 1.0;
    double kBT = 0.1;
    double dt = 1.0e-3;
    double tf = 1.0;
    double x0 = 0.0;
    double clip_x = 4.0;
};

std::string trim(std::string text) {
    auto is_not_space = [](unsigned char ch) { return !std::isspace(ch); };
    text.erase(text.begin(), std::find_if(text.begin(), text.end(), is_not_space));
    text.erase(std::find_if(text.rbegin(), text.rend(), is_not_space).base(), text.end());
    return text;
}

std::vector<std::string> split_nonempty(const std::string& text, char separator) {
    std::vector<std::string> out;
    std::stringstream stream(text);
    std::string item;
    while (std::getline(stream, item, separator)) {
        item = trim(item);
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

void print_help() {
    std::cout
        << "thermo_paper_v2: locked-protocol finite-time moment extractor\n\n"
        << "Required:\n"
        << "  --mode extract-mnist\n"
        << "  --mnist-images PATH --mnist-labels PATH\n"
        << "  --weights-list K1.bin,K2.bin,...\n\n"
        << "Selection and output:\n"
        << "  --indices-in split.csv       CSV with an index column\n"
        << "  --max-samples INT            Applied after index selection\n"
        << "  --out-dir PATH\n"
        << "  --moment-basis raw1|raw12|raw124|central124|shape\n\n"
        << "Dynamics:\n"
        << "  --num-neurons INT --input-dim INT --output-dim INT\n"
        << "  --M INT --J2 FLOAT --J4 FLOAT --mu FLOAT --kBT FLOAT\n"
        << "  --dt FLOAT --tf FLOAT --x0 FLOAT\n"
        << "  --conditions \"kBT=0.1,tf=0.5,J2=1,J4=1;...\"\n"
        << "  --boundary none|hard-clip --clip-x FLOAT\n\n"
        << "Reproducibility:\n"
        << "  --seed INT\n"
        << "  --seed-policy common|independent\n"
        << "  --backend cpu|cuda --threads INT\n";
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
            return argv[++i];
        };

        if (key == "--help" || key == "-h") {
            print_help();
            std::exit(0);
        } else if (key == "--mode") a.mode = need("--mode");
        else if (key == "--backend") a.backend = need("--backend");
        else if (key == "--out-dir") a.out_dir = need("--out-dir");
        else if (key == "--mnist-images") a.images = need("--mnist-images");
        else if (key == "--mnist-labels") a.labels = need("--mnist-labels");
        else if (key == "--indices-in") a.indices_in = need("--indices-in");
        else if (key == "--weights-list") a.weights_list = need("--weights-list");
        else if (key == "--conditions") a.conditions = need("--conditions");
        else if (key == "--moment-basis") a.moment_basis = need("--moment-basis");
        else if (key == "--boundary") a.boundary = need("--boundary");
        else if (key == "--seed-policy") a.seed_policy = need("--seed-policy");
        else if (key == "--M") a.M = std::stoi(need("--M"));
        else if (key == "--num-neurons") a.N = std::stoi(need("--num-neurons"));
        else if (key == "--input-dim") a.input_dim = std::stoi(need("--input-dim"));
        else if (key == "--output-dim") a.output_dim = std::stoi(need("--output-dim"));
        else if (key == "--threads") a.threads = std::stoi(need("--threads"));
        else if (key == "--max-samples") a.max_samples = static_cast<std::size_t>(std::stoull(need("--max-samples")));
        else if (key == "--seed") a.seed = static_cast<std::uint64_t>(std::stoull(need("--seed")));
        else if (key == "--J2") a.J2 = std::stod(need("--J2"));
        else if (key == "--J4") a.J4 = std::stod(need("--J4"));
        else if (key == "--mu") a.mu = std::stod(need("--mu"));
        else if (key == "--kBT") a.kBT = std::stod(need("--kBT"));
        else if (key == "--dt") a.dt = std::stod(need("--dt"));
        else if (key == "--tf") a.tf = std::stod(need("--tf"));
        else if (key == "--x0") a.x0 = std::stod(need("--x0"));
        else if (key == "--clip-x") a.clip_x = std::stod(need("--clip-x"));
        else throw std::runtime_error("Unknown argument: " + key);
    }
    return a;
}

std::vector<fs::path> parse_weight_paths(const std::string& text) {
    const auto items = split_nonempty(text, ',');
    if (items.empty()) throw std::runtime_error("--weights-list is required");
    std::vector<fs::path> out;
    for (const auto& item : items) out.emplace_back(item);
    return out;
}

std::vector<Condition> parse_conditions(const Args& args) {
    if (trim(args.conditions).empty()) {
        return {{args.kBT, args.tf, args.J2, args.J4}};
    }
    std::vector<Condition> out;
    for (const auto& block : split_nonempty(args.conditions, ';')) {
        Condition condition{args.kBT, args.tf, args.J2, args.J4};
        for (const auto& item : split_nonempty(block, ',')) {
            const auto pos = item.find('=');
            if (pos == std::string::npos) {
                throw std::runtime_error("Bad condition entry: " + item);
            }
            const std::string key = trim(item.substr(0, pos));
            const double value = std::stod(trim(item.substr(pos + 1)));
            if (key == "kBT" || key == "T") condition.kBT = value;
            else if (key == "tf" || key == "t_f") condition.tf = value;
            else if (key == "J2" || key == "j2") condition.J2 = value;
            else if (key == "J4" || key == "j4") condition.J4 = value;
            else throw std::runtime_error("Unknown condition key: " + key);
        }
        out.push_back(condition);
    }
    return out;
}

std::vector<std::size_t> read_indices_csv(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open index CSV: " + path.string());
    std::string line;
    if (!std::getline(in, line)) throw std::runtime_error("Empty index CSV: " + path.string());

    const auto header = split_nonempty(line, ',');
    int index_column = -1;
    for (int i = 0; i < static_cast<int>(header.size()); ++i) {
        std::string name = trim(header[static_cast<std::size_t>(i)]);
        std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if (name == "index" || name == "idx") index_column = i;
    }
    if (index_column < 0) {
        throw std::runtime_error("Index CSV must contain an index column");
    }

    std::vector<std::size_t> indices;
    while (std::getline(in, line)) {
        if (trim(line).empty()) continue;
        std::stringstream stream(line);
        std::string cell;
        int column = 0;
        bool found = false;
        while (std::getline(stream, cell, ',')) {
            if (column == index_column) {
                indices.push_back(static_cast<std::size_t>(std::stoull(trim(cell))));
                found = true;
                break;
            }
            ++column;
        }
        if (!found) throw std::runtime_error("Malformed index row: " + line);
    }
    if (indices.empty()) throw std::runtime_error("Index CSV contains no indices");
    return indices;
}

std::vector<std::size_t> select_indices(
    const Args& args,
    std::size_t dataset_size) {
    std::vector<std::size_t> indices;
    if (!args.indices_in.empty()) {
        indices = read_indices_csv(args.indices_in);
    } else {
        indices.resize(dataset_size);
        for (std::size_t i = 0; i < dataset_size; ++i) indices[i] = i;
    }

    for (std::size_t index : indices) {
        if (index >= dataset_size) {
            throw std::runtime_error("Split index is outside the dataset: " + std::to_string(index));
        }
    }
    std::vector<std::size_t> sorted = indices;
    std::sort(sorted.begin(), sorted.end());
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        throw std::runtime_error("Index selection contains duplicates");
    }
    if (args.max_samples > 0 && args.max_samples < indices.size()) {
        indices.resize(args.max_samples);
    }
    return indices;
}

ThermoNetworkParams make_params(const Args& args, const Condition& condition) {
    ThermoNetworkParams p;
    p.num_neurons = args.N;
    p.input_dim = args.input_dim;
    p.output_dim = args.output_dim;
    p.J2 = condition.J2;
    p.J4 = condition.J4;
    p.mu = args.mu;
    p.kBT = condition.kBT;
    p.dt = args.dt;
    p.tf = condition.tf;
    p.x0 = args.x0;
    if (args.boundary == "none") {
        p.use_clip = false;
    } else if (args.boundary == "hard-clip") {
        p.use_clip = true;
    } else {
        throw std::runtime_error("--boundary must be none or hard-clip");
    }
    p.clip_x = args.clip_x;
    return p;
}

std::uint64_t local_seed(
    const Args& args,
    std::size_t original_index,
    int reservoir,
    int condition) {
    std::uint64_t value = args.seed + 2700000ULL +
                          static_cast<std::uint64_t>(original_index) * 1009ULL;
    if (args.seed_policy == "independent") {
        value += 1000003ULL * static_cast<std::uint64_t>(reservoir) +
                 10007ULL * static_cast<std::uint64_t>(condition);
    } else if (args.seed_policy != "common") {
        throw std::runtime_error("--seed-policy must be common or independent");
    }
    return value;
}

void reduce_sum_double_vector(std::vector<double>& values, int rank, int size) {
#if THERMO_USE_MPI
    if (size > 1) {
        if (values.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("MPI vector exceeds MPI int count limit");
        }
        std::vector<double> result;
        if (rank == 0) result.resize(values.size(), 0.0);
        MPI_Reduce(
            values.data(),
            rank == 0 ? result.data() : nullptr,
            static_cast<int>(values.size()),
            MPI_DOUBLE,
            MPI_SUM,
            0,
            MPI_COMM_WORLD);
        if (rank == 0) values.swap(result);
    }
#else
    (void)rank;
    (void)size;
#endif
}

void reduce_sum_int_vector(std::vector<int>& values, int rank, int size) {
#if THERMO_USE_MPI
    if (size > 1) {
        std::vector<int> result;
        if (rank == 0) result.resize(values.size(), 0);
        MPI_Reduce(
            values.data(),
            rank == 0 ? result.data() : nullptr,
            static_cast<int>(values.size()),
            MPI_INT,
            MPI_SUM,
            0,
            MPI_COMM_WORLD);
        if (rank == 0) values.swap(result);
    }
#else
    (void)rank;
    (void)size;
#endif
}

std::string json_escape(const std::string& value) {
    std::ostringstream out;
    for (char ch : value) {
        switch (ch) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default: out << ch; break;
        }
    }
    return out.str();
}

std::vector<std::string> channel_labels(MomentBasis basis) {
    switch (basis) {
        case MomentBasis::Raw1: return {"ex1"};
        case MomentBasis::Raw12: return {"ex1", "ex2"};
        case MomentBasis::Raw124: return {"ex1", "ex2", "ex4"};
        case MomentBasis::Central124: return {"mean", "variance", "mu4"};
        case MomentBasis::Shape: return {"mean", "variance", "excess_kurtosis"};
    }
    throw std::runtime_error("Unhandled moment basis");
}

void run_extract(const Args& args, int rank, int size) {
    if (args.images.empty() || args.labels.empty()) {
        throw std::runtime_error("--mnist-images and --mnist-labels are required");
    }
    if (args.weights_list.empty()) throw std::runtime_error("--weights-list is required");
    if (args.backend != "cpu" && args.backend != "cuda") {
        throw std::runtime_error("--backend must be cpu or cuda");
    }

    const MomentBasis basis = parse_moment_basis(args.moment_basis);
    const auto condition_list = parse_conditions(args);
    const auto weight_paths = parse_weight_paths(args.weights_list);

    MnistDataset dataset = load_mnist_idx(args.images, args.labels, 0);
    if (dataset.rows * dataset.cols != args.input_dim) {
        throw std::runtime_error("input_dim does not match IDX image dimensions");
    }
    const auto selected = select_indices(args, dataset.images.size());

    std::vector<ThermoWeights> reservoirs;
    reservoirs.reserve(weight_paths.size());
    for (const auto& path : weight_paths) {
        ThermoWeights weights = load_thermo_weights_binary_v2(path);
        if (weights.num_neurons != args.N ||
            weights.input_dim != args.input_dim ||
            weights.output_dim != args.output_dim) {
            throw std::runtime_error("Weight dimensions do not match the locked configuration: " + path.string());
        }
        reservoirs.push_back(std::move(weights));
    }

    if (args.backend == "cuda") {
        if (!moment_statistics_cuda_available()) {
            throw std::runtime_error("CUDA backend requested but no CUDA device is available");
        }
        moment_statistics_cuda_set_device_for_rank(rank);
    }

    const int R = static_cast<int>(reservoirs.size());
    const int C = static_cast<int>(condition_list.size());
    const int channels = moment_basis_channels(basis);
    const int block_dim = channels * args.N;
    const int feature_dim = block_dim * R * C;
    const int blocks = R * C;
    const std::size_t S = selected.size();

    std::vector<double> features(S * static_cast<std::size_t>(feature_dim), 0.0);
    std::vector<double> clip_events(S * static_cast<std::size_t>(blocks), 0.0);
    std::vector<double> total_updates(S * static_cast<std::size_t>(blocks), 0.0);
    std::vector<double> max_pre(S * static_cast<std::size_t>(blocks), 0.0);
    std::vector<double> max_final(S * static_cast<std::size_t>(blocks), 0.0);
    std::vector<int> flags(S, 0);

    const auto start = std::chrono::steady_clock::now();
    for (std::size_t sample = static_cast<std::size_t>(rank);
         sample < S;
         sample += static_cast<std::size_t>(size)) {
        const std::size_t original_index = selected[sample];
        const auto& image = dataset.images[original_index];
        int block = 0;
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                const ThermoNetworkParams p = make_params(args, condition_list[static_cast<std::size_t>(c)]);
                const std::uint64_t seed = local_seed(args, original_index, r, c);
                const MomentStatistics stats = args.backend == "cuda"
                    ? simulate_moment_statistics_cuda(image, p, reservoirs[static_cast<std::size_t>(r)], args.M, seed)
                    : simulate_moment_statistics_cpu(image, p, reservoirs[static_cast<std::size_t>(r)], args.M, seed);
                const std::vector<double> block_feature = build_moment_features(stats, basis);

                const std::size_t feature_offset =
                    sample * static_cast<std::size_t>(feature_dim) +
                    static_cast<std::size_t>(block) * block_dim;
                std::copy(
                    block_feature.begin(),
                    block_feature.end(),
                    features.begin() + static_cast<std::ptrdiff_t>(feature_offset));

                const std::size_t diag =
                    sample * static_cast<std::size_t>(blocks) +
                    static_cast<std::size_t>(block);
                clip_events[diag] = static_cast<double>(stats.clip_events);
                total_updates[diag] = static_cast<double>(stats.total_updates);
                max_pre[diag] = stats.max_abs_pre_boundary;
                max_final[diag] = stats.max_abs_final;
                ++block;
            }
        }
        flags[sample] = 1;
    }

    reduce_sum_double_vector(features, rank, size);
    reduce_sum_double_vector(clip_events, rank, size);
    reduce_sum_double_vector(total_updates, rank, size);
    reduce_sum_double_vector(max_pre, rank, size);
    reduce_sum_double_vector(max_final, rank, size);
    reduce_sum_int_vector(flags, rank, size);

    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();

    if (rank != 0) return;
    fs::create_directories(args.out_dir);
    for (std::size_t i = 0; i < S; ++i) {
        if (flags[i] != 1) {
            throw std::runtime_error("MPI extraction did not fill every sample exactly once");
        }
    }

    const auto labels = channel_labels(basis);
    {
        std::ofstream out(args.out_dir / "features.csv");
        if (!out) throw std::runtime_error("Cannot create features.csv");
        out << std::setprecision(17);
        out << "index,label";
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                for (const auto& channel : labels) {
                    for (int i = 0; i < args.N; ++i) {
                        out << ",r" << r << "_c" << c << '_' << channel << '_' << i;
                    }
                }
            }
        }
        out << '\n';

        for (std::size_t sample = 0; sample < S; ++sample) {
            const std::size_t original_index = selected[sample];
            out << original_index << ',' << static_cast<int>(dataset.labels[original_index]);
            const std::size_t offset = sample * static_cast<std::size_t>(feature_dim);
            for (int d = 0; d < feature_dim; ++d) {
                out << ',' << features[offset + static_cast<std::size_t>(d)];
            }
            out << '\n';
        }
    }

    double aggregate_clip_events = 0.0;
    double aggregate_updates = 0.0;
    double aggregate_max_pre = 0.0;
    double aggregate_max_final = 0.0;
    {
        std::ofstream out(args.out_dir / "moment_diagnostics.csv");
        if (!out) throw std::runtime_error("Cannot create moment_diagnostics.csv");
        out << std::setprecision(17);
        out << "index,label,reservoir,condition,clip_events,total_updates,clip_fraction,max_abs_pre_boundary,max_abs_final\n";
        for (std::size_t sample = 0; sample < S; ++sample) {
            const std::size_t original_index = selected[sample];
            for (int block = 0; block < blocks; ++block) {
                const std::size_t diag = sample * static_cast<std::size_t>(blocks) + block;
                const double updates = total_updates[diag];
                const double fraction = updates > 0.0 ? clip_events[diag] / updates : 0.0;
                out << original_index << ','
                    << static_cast<int>(dataset.labels[original_index]) << ','
                    << block / C << ',' << block % C << ','
                    << clip_events[diag] << ',' << updates << ',' << fraction << ','
                    << max_pre[diag] << ',' << max_final[diag] << '\n';
                aggregate_clip_events += clip_events[diag];
                aggregate_updates += updates;
                aggregate_max_pre = std::max(aggregate_max_pre, max_pre[diag]);
                aggregate_max_final = std::max(aggregate_max_final, max_final[diag]);
            }
        }
    }

    {
        std::ofstream out(args.out_dir / "response_spectrum_manifest.csv");
        if (!out) throw std::runtime_error("Cannot create response_spectrum_manifest.csv");
        out << "block,reservoir,condition,weights_file,kBT,tf,J2,J4,feature_start,feature_end,moment_basis,seed_policy\n";
        int block = 0;
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                const int begin = block * block_dim;
                const int end = begin + block_dim - 1;
                const auto& condition = condition_list[static_cast<std::size_t>(c)];
                out << block << ',' << r << ',' << c << ','
                    << '"' << weight_paths[static_cast<std::size_t>(r)].string() << '"' << ','
                    << condition.kBT << ',' << condition.tf << ','
                    << condition.J2 << ',' << condition.J4 << ','
                    << begin << ',' << end << ','
                    << moment_basis_name(basis) << ',' << args.seed_policy << '\n';
                ++block;
            }
        }
    }

    {
        std::ofstream out(args.out_dir / "paper_v2_extract_summary.json");
        if (!out) throw std::runtime_error("Cannot create paper_v2_extract_summary.json");
        out << std::setprecision(17);
        out << "{\n"
            << "  \"schema_version\": 2,\n"
            << "  \"count\": " << S << ",\n"
            << "  \"feature_dim\": " << feature_dim << ",\n"
            << "  \"block_dim\": " << block_dim << ",\n"
            << "  \"num_reservoirs\": " << R << ",\n"
            << "  \"num_conditions\": " << C << ",\n"
            << "  \"num_neurons\": " << args.N << ",\n"
            << "  \"M\": " << args.M << ",\n"
            << "  \"moment_basis\": \"" << json_escape(moment_basis_name(basis)) << "\",\n"
            << "  \"backend\": \"" << json_escape(args.backend) << "\",\n"
            << "  \"seed\": " << args.seed << ",\n"
            << "  \"seed_policy\": \"" << json_escape(args.seed_policy) << "\",\n"
            << "  \"boundary\": \"" << json_escape(args.boundary) << "\",\n"
            << "  \"clip_x\": " << args.clip_x << ",\n"
            << "  \"mu\": " << args.mu << ",\n"
            << "  \"dt\": " << args.dt << ",\n"
            << "  \"aggregate_clip_events\": " << aggregate_clip_events << ",\n"
            << "  \"aggregate_total_updates\": " << aggregate_updates << ",\n"
            << "  \"aggregate_clip_fraction\": "
            << (aggregate_updates > 0.0 ? aggregate_clip_events / aggregate_updates : 0.0) << ",\n"
            << "  \"max_abs_pre_boundary\": " << aggregate_max_pre << ",\n"
            << "  \"max_abs_final\": " << aggregate_max_final << ",\n"
            << "  \"elapsed_sec\": " << elapsed << ",\n"
            << "  \"images\": \"" << json_escape(args.images.string()) << "\",\n"
            << "  \"labels\": \"" << json_escape(args.labels.string()) << "\",\n"
            << "  \"indices_in\": \"" << json_escape(args.indices_in.string()) << "\"\n"
            << "}\n";
    }

    std::cout << "Paper-v2 feature extraction complete.\n"
              << "Samples       = " << S << '\n'
              << "Feature dim   = " << feature_dim << '\n'
              << "Moment basis  = " << moment_basis_name(basis) << '\n'
              << "Clip fraction = "
              << (aggregate_updates > 0.0 ? aggregate_clip_events / aggregate_updates : 0.0) << '\n'
              << "Elapsed       = " << elapsed << " s\n"
              << "Output        = " << fs::absolute(args.out_dir) << '\n';
}

} // namespace

int main(int argc, char** argv) {
    // Handle --help before MPI_Init. Calling std::exit() after MPI_Init
    // bypasses MPI_Finalize and makes mpirun report an improper exit.
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_help();
            return 0;
        }
    }

#if THERMO_USE_MPI
    MPI_Init(&argc, &argv);
#endif
    int rank = 0;
    int size = 1;
#if THERMO_USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif

    try {
        const Args args = parse_args(argc, argv);
#ifdef _OPENMP
        if (args.threads > 0) omp_set_num_threads(args.threads);
#endif
        if (args.mode == "extract-mnist") {
            run_extract(args, rank, size);
        } else {
            throw std::runtime_error("Unknown mode: " + args.mode);
        }
    } catch (const std::exception& error) {
        std::cerr << "ERROR(rank " << rank << "): " << error.what() << '\n';
#if THERMO_USE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#else
        return 1;
#endif
    }

#if THERMO_USE_MPI
    MPI_Finalize();
#endif
    return 0;
}
