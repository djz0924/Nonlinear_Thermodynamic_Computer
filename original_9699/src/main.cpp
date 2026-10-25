#include "csv_writer.hpp"
#include "feature_extractor.hpp"
#include "readout_trainer.hpp"
#include "response_spectrum.hpp"
#include "thermo_network.hpp"
#include "thermo_single_neuron.hpp"
#include "thermo_cuda.hpp"
#include "trainable_k.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if THERMO_USE_MPI
#include <mpi.h>
#endif

using namespace thermo;

namespace {

struct CliArgs {
    std::string mode = "single"; // single | network-demo | mnist-forward | mnist-extract-features | mnist-extract-features-moments | mnist-extract-features-moments3 | mnist-extract-features-energy | mnist-train-readout | mnist-eval-readout | mnist-eval-readout-moments | mnist-eval-readout-moments3 | mnist-eval-readout-energy | mnist-eval-feature-file | mnist-feature-repeatability | mnist-train-k-readout | mnist-train-k-readout-energy | cuda-info
    std::string backend = "cpu"; // cpu | cuda
    std::string boundary = "none"; // none | hard-clip
    std::filesystem::path out_dir = "outputs_cpp_omp_mpi";
    int M = 4096;
    int num_inputs = 81;
    double I_min = -5.0;
    double I_max = 5.0;
    double dt = 1.0e-3;
    double tf = 1.0;
    double J2 = 1.0;
    double J4 = 1.0;
    double mu = 1.0;
    double kBT = 1.0;
    double sW = 0.15;
    double sK = 0.10;
    double sB = 0.02;
    double sF = 0.10;
    int repeats = 3;
    std::uint64_t seed = 20260609ULL;
    bool use_clip = false;
    double clip_x = 4.0;
    bool run_dt_convergence = false;
    std::string dt_list = "1e-3,5e-4,2.5e-4";
    int threads = 0;

    int num_neurons = 32;
    int input_dim = 784;
    int output_dim = 10;
    std::filesystem::path mnist_images;
    std::filesystem::path mnist_labels;
    // Generic CSV/vector dataset inputs.
    std::string data_format = "idx"; // idx | csv
    std::filesystem::path csv_input;
    std::filesystem::path csv_labels;
    double csv_scale = 1.0;
    std::size_t max_images = 100;

    std::filesystem::path weights_in;
    std::filesystem::path weights_out;
    std::string weights_list;
    std::string conditions;
    std::string input_normalize = "none"; // none | image01 | zscore
    std::filesystem::path normalizer_in;
    std::filesystem::path normalizer_out;
    std::filesystem::path features_in;
    std::filesystem::path readout_in;
    std::filesystem::path readout_out;
    int epochs = 80;
    int batch_size = 128;
    double lr = 0.05;
    double l2 = 1.0e-4;
    double k_lr = 0.01;
    double f_lr = 0.05;
    double l2_k = 1.0e-5;
    double l2_f = 1.0e-4;
    bool train_bias = true;
    bool zero_recurrent_w = false;
    bool no_standardize = false;
};

void print_help() {
    std::cout << "thermo_cpp OpenMP+MPI thermodynamic computing prototype\n\n"
              << "Modes:\n"
              << "  --mode single                  Single-neuron golden model, CSV outputs.\n"
              << "  --mode network-demo            Random thermodynamic network forward demo.\n"
              << "  --mode mnist-forward           MNIST forward simulation with random weights.\n"
              << "  --mode mnist-extract-features  Save/load fixed network weights and extract MNIST mean features.\n"
              << "  --mode mnist-extract-features-moments  V7: extract [mean, variance] distributional features.\n"
              << "  --mode mnist-extract-features-moments3 V7: extract [mean, variance, third-central-moment] features.\n"
              << "  --mode mnist-extract-features-energy   V8: extract [E[x], E[x^2], E[x^4]] thermodynamic energy/raw-moment features.\n"
              << "  --mode mnist-train-readout     Train softmax linear readout from features.csv.\n"
              << "  --mode mnist-eval-readout      Evaluate fixed network + trained readout on MNIST mean features.\n"
              << "  --mode mnist-eval-readout-moments  V7: evaluate readout using [mean, variance] features.\n"
              << "  --mode mnist-eval-readout-moments3 V7: evaluate readout using [mean, variance, third-central-moment] features.\n"
              << "  --mode mnist-eval-readout-energy   V8: evaluate readout using [E[x], E[x^2], E[x^4]] features.\n"
              << "  --mode mnist-eval-feature-file Evaluate a saved features.csv without rerunning dynamics.\n"
              << "  --mode mnist-feature-repeatability  Measure same-image feature noise versus between-image signal.\n"
              << "  --mode mnist-train-k-readout  V5: train input coupling K + softmax readout with a deterministic thermodynamic surrogate.\n"
              << "  --mode mnist-train-k-readout-energy  V9: train K with an energy-aware surrogate feature [x, x^2, x^4].\n"
              << "  --mode extract-features-energy-csv   General CSV/vector dataset: extract [E[x], E[x^2], E[x^4]].\n"
              << "  --mode eval-readout-energy-csv       General CSV/vector dataset: online SDE eval with energy features.\n"
              << "  --mode train-k-readout-energy-csv    General CSV/vector dataset: energy-aware trainable K surrogate.\n"
              << "  --mode mnist-extract-response-spectrum  General V10: MNIST/IDX multi-reservoir, multi-condition response spectrum.\n"
              << "  --mode extract-response-spectrum-csv    General V10: CSV multi-reservoir, multi-condition response spectrum.\n"
              << "  --mode cuda-info              Print CUDA backend/device information.\n\n"
              << "Common options:\n"
              << "  --out-dir PATH\n"
              << "  --M INT\n"
              << "  --dt FLOAT --tf FLOAT --seed INT\n"
              << "  --J2 FLOAT --J4 FLOAT --mu FLOAT --kBT FLOAT\n"
              << "  --threads INT                  Set OpenMP thread count.\n"
              << "  --boundary none|hard-clip      Explicit state-boundary policy.\n"
              << "  --clip-x FLOAT                 Hard-clip threshold; legacy use also enables clipping.\n"
              << "  --backend cpu|cuda             Dynamics backend for MNIST extraction/eval/repeatability. Default: cpu.\n"
              << "                                CUDA requires building with -DTHERMO_ENABLE_CUDA=ON.\n\n"
              << "Single-neuron options:\n"
              << "  --num-inputs INT --I-min FLOAT --I-max FLOAT\n"
              << "  --run-dt-convergence --dt-list 1e-3,5e-4,2.5e-4\n\n"
              << "Network/MNIST options:\n"
              << "  --num-neurons INT --input-dim INT --output-dim INT\n"
              << "  --mnist-images PATH --mnist-labels PATH --max-images INT\n"
              << "  --data-format idx|csv --csv-input PATH [--csv-labels PATH] --csv-scale FLOAT\n"
              << "     CSV format: index,label,x0,... or label,x0,...; if --csv-labels is used, labels may be separate.\n"
              << "     Aliases: --data-x PATH -> --csv-input, --data-y PATH -> --csv-labels.\n"
              << "  --weights-in PATH --weights-out PATH\n"
              << "  --weights-list K1.bin,K2.bin,...          V10 response spectrum reservoir list.\n"
              << "  --conditions \"kBT=0.1,tf=1.0,J4=1.0;kBT=0.05,tf=0.7,J4=1.0\"\n"
              << "  --input-normalize none|image01|zscore --normalizer-in PATH --normalizer-out PATH\n"
              << "  --sW FLOAT --sK FLOAT --sB FLOAT --sF FLOAT   Random weight scales for new networks.\n"
              << "  --repeats INT                  Repeats for mnist-feature-repeatability.\n\n"
              << "Readout options:\n"
              << "  --features-in PATH --readout-in PATH --readout-out PATH\n"
              << "  --epochs INT --batch-size INT --lr FLOAT --l2 FLOAT --no-standardize\n"
              << "\nV5 trainable-K options:\n"
              << "  --k-lr FLOAT --f-lr FLOAT --l2-k FLOAT --l2-f FLOAT\n"
              << "  --no-train-bias --zero-recurrent-w\n";
}

CliArgs parse_args(int argc, char** argv) {
    CliArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
            return argv[++i];
        };
        if (key == "--help" || key == "-h") { print_help(); std::exit(0); }
        else if (key == "--mode") a.mode = need("--mode");
        else if (key == "--out-dir") a.out_dir = need("--out-dir");
        else if (key == "--backend") a.backend = need("--backend");
        else if (key == "--boundary") a.boundary = need("--boundary");
        else if (key == "--M") a.M = std::stoi(need("--M"));
        else if (key == "--num-inputs") a.num_inputs = std::stoi(need("--num-inputs"));
        else if (key == "--I-min") a.I_min = std::stod(need("--I-min"));
        else if (key == "--I-max") a.I_max = std::stod(need("--I-max"));
        else if (key == "--dt") a.dt = std::stod(need("--dt"));
        else if (key == "--tf") a.tf = std::stod(need("--tf"));
        else if (key == "--J2") a.J2 = std::stod(need("--J2"));
        else if (key == "--J4") a.J4 = std::stod(need("--J4"));
        else if (key == "--mu") a.mu = std::stod(need("--mu"));
        else if (key == "--kBT") a.kBT = std::stod(need("--kBT"));
        else if (key == "--sW") a.sW = std::stod(need("--sW"));
        else if (key == "--sK") a.sK = std::stod(need("--sK"));
        else if (key == "--sB" || key == "--sb") a.sB = std::stod(need("--sB"));
        else if (key == "--sF") a.sF = std::stod(need("--sF"));
        else if (key == "--repeats") a.repeats = std::stoi(need("--repeats"));
        else if (key == "--seed") a.seed = static_cast<std::uint64_t>(std::stoull(need("--seed")));
        else if (key == "--threads") a.threads = std::stoi(need("--threads"));
        else if (key == "--clip-x") { a.use_clip = true; a.clip_x = std::stod(need("--clip-x")); }
        else if (key == "--run-dt-convergence") a.run_dt_convergence = true;
        else if (key == "--dt-list") a.dt_list = need("--dt-list");
        else if (key == "--num-neurons") a.num_neurons = std::stoi(need("--num-neurons"));
        else if (key == "--input-dim") a.input_dim = std::stoi(need("--input-dim"));
        else if (key == "--output-dim") a.output_dim = std::stoi(need("--output-dim"));
        else if (key == "--mnist-images") a.mnist_images = need("--mnist-images");
        else if (key == "--mnist-labels") a.mnist_labels = need("--mnist-labels");
        else if (key == "--data-format") a.data_format = need("--data-format");
        else if (key == "--csv-input" || key == "--data-x" || key == "--train-x" || key == "--test-x") a.csv_input = need(key.c_str());
        else if (key == "--csv-labels" || key == "--csv-label" || key == "--data-y" || key == "--train-y" || key == "--test-y") a.csv_labels = need(key.c_str());
        else if (key == "--csv-scale") a.csv_scale = std::stod(need("--csv-scale"));
        else if (key == "--max-images" || key == "--max-samples") a.max_images = static_cast<std::size_t>(std::stoull(need(key.c_str())));
        else if (key == "--weights-in") a.weights_in = need("--weights-in");
        else if (key == "--weights-out") a.weights_out = need("--weights-out");
        else if (key == "--weights-list") a.weights_list = need("--weights-list");
        else if (key == "--conditions") a.conditions = need("--conditions");
        else if (key == "--input-normalize") a.input_normalize = need("--input-normalize");
        else if (key == "--normalizer-in") a.normalizer_in = need("--normalizer-in");
        else if (key == "--normalizer-out") a.normalizer_out = need("--normalizer-out");
        else if (key == "--features-in") a.features_in = need("--features-in");
        else if (key == "--readout-in") a.readout_in = need("--readout-in");
        else if (key == "--readout-out") a.readout_out = need("--readout-out");
        else if (key == "--epochs") a.epochs = std::stoi(need("--epochs"));
        else if (key == "--batch-size") a.batch_size = std::stoi(need("--batch-size"));
        else if (key == "--lr") a.lr = std::stod(need("--lr"));
        else if (key == "--l2") a.l2 = std::stod(need("--l2"));
        else if (key == "--k-lr") a.k_lr = std::stod(need("--k-lr"));
        else if (key == "--f-lr") a.f_lr = std::stod(need("--f-lr"));
        else if (key == "--l2-k") a.l2_k = std::stod(need("--l2-k"));
        else if (key == "--l2-f") a.l2_f = std::stod(need("--l2-f"));
        else if (key == "--no-train-bias") a.train_bias = false;
        else if (key == "--zero-recurrent-w") a.zero_recurrent_w = true;
        else if (key == "--no-standardize") a.no_standardize = true;
        else throw std::runtime_error("Unknown argument: " + key);
    }
    return a;
}

ThermoNetworkParams make_network_params(const CliArgs& args) {
    ThermoNetworkParams p;
    p.num_neurons = args.num_neurons;
    p.input_dim = args.input_dim;
    p.output_dim = args.output_dim;
    p.J2 = args.J2;
    p.J4 = args.J4;
    p.mu = args.mu;
    p.kBT = args.kBT;
    p.dt = args.dt;
    p.tf = args.tf;
    if (args.boundary == "none") {
        p.use_clip = false;
    } else if (args.boundary == "hard-clip") {
        p.use_clip = true;
    } else {
        throw std::runtime_error("--boundary must be none or hard-clip");
    }
    // Backward compatibility: explicitly passing --clip-x implies hard clipping.
    if (args.use_clip) p.use_clip = true;
    p.clip_x = args.clip_x;
    return p;
}

void check_mnist_paths(const CliArgs& args, const std::string& mode) {
    if (args.mnist_images.empty() || args.mnist_labels.empty()) {
        throw std::runtime_error("--mnist-images and --mnist-labels are required for --mode " + mode);
    }
}

void check_csv_paths(const CliArgs& args, const std::string& mode) {
    if (args.csv_input.empty()) {
        throw std::runtime_error("--csv-input/--data-x is required for --mode " + mode);
    }
}

void run_single(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    if (args.boundary != "none" && args.boundary != "hard-clip") {
        throw std::runtime_error("--boundary must be none or hard-clip");
    }
    const bool boundary_clip = (args.boundary == "hard-clip") || args.use_clip;
    const auto I_values = linspace(args.I_min, args.I_max, args.num_inputs);
    SingleNeuronParams p_quad;
    p_quad.J2 = args.J2; p_quad.mu = args.mu; p_quad.kBT = args.kBT;
    p_quad.J4 = 0.0; p_quad.dt = args.dt; p_quad.tf = args.tf; p_quad.use_clip = boundary_clip; p_quad.clip_x = args.clip_x;
    SingleNeuronParams p_quart;
    p_quart.J2 = args.J2; p_quart.mu = args.mu; p_quart.kBT = args.kBT;
    p_quart.J4 = args.J4; p_quart.dt = args.dt; p_quart.tf = args.tf; p_quart.use_clip = boundary_clip; p_quart.clip_x = args.clip_x;

    auto quad = simulate_single_response_omp_mpi(I_values, p_quad, args.M, args.seed, rank, size, 1);
    auto quart = simulate_single_response_omp_mpi(I_values, p_quart, args.M, args.seed + 1, rank, size, 2);

    save_single_response_csv(args.out_dir / "single_neuron_response.csv", quad, quart, args.M, p_quad, p_quart, rank);
    save_single_response_wide_csv(args.out_dir / "single_neuron_response_wide.csv", quad, quart, p_quad, rank);
    save_sampling_error_csv(args.out_dir / "sampling_error_vs_M.csv", linspace(args.I_min, args.I_max, 21), p_quart,
                            {256, 512, 1024, 2048, 4096}, args.seed + 10, rank, size);
    if (args.run_dt_convergence) {
        run_single_dt_convergence(args.out_dir, I_values, p_quart, args.M, parse_dt_list(args.dt_list), args.seed, rank, size);
    }

    if (rank == 0) {
        double ss = 0.0, max_abs = 0.0, mean_sem = 0.0;
        for (std::size_t i = 0; i < quad.I.size(); ++i) {
            const double exact = quadratic_exact_mean(quad.I[i], p_quad.J2, p_quad.mu, p_quad.tf);
            const double err = quad.mean[i] - exact;
            ss += err * err;
            max_abs = std::max(max_abs, std::abs(err));
            mean_sem += quad.sem[i];
        }
        const double rms = std::sqrt(ss / static_cast<double>(quad.I.size()));
        mean_sem /= static_cast<double>(quad.I.size());
        std::cout << "========== OpenMP+MPI Single Neuron ==========" << '\n'
                  << "MPI ranks   = " << size << '\n'
#ifdef _OPENMP
                  << "OMP threads = " << omp_get_max_threads() << '\n'
#else
                  << "OMP threads = 1" << '\n'
#endif
                  << "Nt          = " << p_quart.nt() << '\n'
                  << "M total     = " << args.M << '\n'
                  << "RMS error   = " << rms << '\n'
                  << "Max abs err = " << max_abs << '\n'
                  << "Mean SEM    = " << mean_sem << '\n'
                  << "Output dir  = " << std::filesystem::absolute(args.out_dir) << '\n';
    }
}

void run_network(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    auto p = make_network_params(args);
    run_network_demo(args.out_dir, p, args.M, args.seed, rank, size);
    if (rank == 0) std::cout << "Network demo complete. Output dir = " << std::filesystem::absolute(args.out_dir) << '\n';
}

void run_mnist(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-forward");
    auto p = make_network_params(args);
    auto res = run_mnist_forward_random_weights(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p, args.M, args.seed, rank, size);
    if (rank == 0) {
        std::cout << "MNIST random-weight forward complete.\n"
                  << "Images   = " << res.count << "\n"
                  << "Accuracy = " << res.accuracy << " (random weights; this is only a pipeline/performance test)\n"
                  << "Elapsed  = " << res.elapsed_sec << " s\n";
    }
}

void run_extract_features(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-extract-features");
    auto p = make_network_params(args);
    auto res = run_mnist_extract_features(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                          args.M, args.seed, args.weights_in, args.weights_out,
                                          args.sW, args.sK, args.sB, args.sF, args.backend, rank, size);
    if (rank == 0) {
        const auto wfile = args.weights_out.empty() ? (args.out_dir / "thermo_weights.bin") : args.weights_out;
        std::cout << "MNIST feature extraction complete.\n"
                  << "Images       = " << res.count << "\n"
                  << "Features     = " << (args.out_dir / "features.csv") << "\n"
                  << "Weights file = " << (args.weights_in.empty() ? wfile : args.weights_in) << "\n"
                  << "Elapsed      = " << res.elapsed_sec << " s\n";
    }
}


void run_extract_features_moments(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-extract-features-moments");
    auto p = make_network_params(args);
    auto res = run_mnist_extract_features_moments(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                                  args.M, args.seed, args.weights_in, args.weights_out,
                                                  args.sW, args.sK, args.sB, args.sF, args.backend, rank, size);
    if (rank == 0) {
        const auto wfile = args.weights_out.empty() ? (args.out_dir / "thermo_weights.bin") : args.weights_out;
        std::cout << "MNIST moments feature extraction complete.\n"
                  << "Images       = " << res.count << "\n"
                  << "Features     = " << (args.out_dir / "features.csv") << "\n"
                  << "Feature dim  = " << (2 * args.num_neurons) << "\n"
                  << "Weights file = " << (args.weights_in.empty() ? wfile : args.weights_in) << "\n"
                  << "Elapsed      = " << res.elapsed_sec << " s\n";
    }
}


void run_extract_features_moments3(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-extract-features-moments3");
    auto p = make_network_params(args);
    auto res = run_mnist_extract_features_moments3(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                                   args.M, args.seed, args.weights_in, args.weights_out,
                                                   args.sW, args.sK, args.sB, args.sF, args.backend, rank, size);
    if (rank == 0) {
        const auto wfile = args.weights_out.empty() ? (args.out_dir / "thermo_weights.bin") : args.weights_out;
        std::cout << "MNIST moments3 feature extraction complete.\n"
                  << "Images       = " << res.count << "\n"
                  << "Features     = " << (args.out_dir / "features.csv") << "\n"
                  << "Feature dim  = " << (3 * args.num_neurons) << "\n"
                  << "Weights file = " << (args.weights_in.empty() ? wfile : args.weights_in) << "\n"
                  << "Elapsed      = " << res.elapsed_sec << " s\n";
    }
}


void run_extract_features_energy(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-extract-features-energy");
    auto p = make_network_params(args);
    auto res = run_mnist_extract_features_energy(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                                 args.M, args.seed, args.weights_in, args.weights_out,
                                                 args.sW, args.sK, args.sB, args.sF, args.backend, rank, size);
    if (rank == 0) {
        const auto wfile = args.weights_out.empty() ? (args.out_dir / "thermo_weights.bin") : args.weights_out;
        std::cout << "MNIST energy/raw-moment feature extraction complete.\n"
                  << "Images       = " << res.count << "\n"
                  << "Features     = " << (args.out_dir / "features.csv") << "\n"
                  << "Feature dim  = " << (3 * args.num_neurons) << "\n"
                  << "Weights file = " << (args.weights_in.empty() ? wfile : args.weights_in) << "\n"
                  << "Elapsed      = " << res.elapsed_sec << " s\n";
    }
}

void run_extract_features_energy_csv(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_csv_paths(args, "extract-features-energy-csv");
    auto p = make_network_params(args);
    auto res = run_csv_extract_features_energy(args.out_dir, args.csv_input, args.csv_labels, args.max_images, args.csv_scale, p,
                                               args.M, args.seed, args.weights_in, args.weights_out,
                                               args.sW, args.sK, args.sB, args.sF, args.backend, rank, size);
    if (rank == 0) {
        const auto wfile = args.weights_out.empty() ? (args.out_dir / "thermo_weights.bin") : args.weights_out;
        std::cout << "CSV energy/raw-moment feature extraction complete.\n"
                  << "Samples      = " << res.count << "\n"
                  << "Features     = " << (args.out_dir / "features.csv") << "\n"
                  << "Feature dim  = " << (3 * args.num_neurons) << "\n"
                  << "Weights file = " << (args.weights_in.empty() ? wfile : args.weights_in) << "\n"
                  << "Elapsed      = " << res.elapsed_sec << " s\n";
    }
}


void run_extract_response_spectrum_mnist(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-extract-response-spectrum");
    if (args.weights_list.empty()) throw std::runtime_error("--weights-list is required for mnist-extract-response-spectrum");
    auto p = make_network_params(args);
    auto res = run_mnist_extract_response_spectrum(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                                   args.M, args.seed, args.weights_list, args.conditions,
                                                   args.input_normalize, args.normalizer_in, args.normalizer_out,
                                                   args.backend, rank, size);
    if (rank == 0) {
        std::cout << "MNIST response-spectrum feature extraction complete.\n"
                  << "Images       = " << res.count << "\n"
                  << "Features     = " << (args.out_dir / "features.csv") << "\n"
                  << "Manifest     = " << (args.out_dir / "response_spectrum_manifest.csv") << "\n"
                  << "Weights list = " << args.weights_list << "\n"
                  << "Conditions   = " << (args.conditions.empty() ? "base" : args.conditions) << "\n"
                  << "Elapsed      = " << res.elapsed_sec << " s\n";
    }
}

void run_extract_response_spectrum_csv(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_csv_paths(args, "extract-response-spectrum-csv");
    if (args.weights_list.empty()) throw std::runtime_error("--weights-list is required for extract-response-spectrum-csv");
    auto p = make_network_params(args);
    auto res = run_csv_extract_response_spectrum(args.out_dir, args.csv_input, args.csv_labels, args.max_images, args.csv_scale, p,
                                                 args.M, args.seed, args.weights_list, args.conditions,
                                                 args.input_normalize, args.normalizer_in, args.normalizer_out,
                                                 args.backend, rank, size);
    if (rank == 0) {
        std::cout << "CSV response-spectrum feature extraction complete.\n"
                  << "Samples      = " << res.count << "\n"
                  << "Features     = " << (args.out_dir / "features.csv") << "\n"
                  << "Manifest     = " << (args.out_dir / "response_spectrum_manifest.csv") << "\n"
                  << "Weights list = " << args.weights_list << "\n"
                  << "Conditions   = " << (args.conditions.empty() ? "base" : args.conditions) << "\n"
                  << "Elapsed      = " << res.elapsed_sec << " s\n";
    }
}

void run_train_readout(const CliArgs& args, int rank) {
    std::filesystem::create_directories(args.out_dir);
    const auto features_path = args.features_in.empty() ? (args.out_dir / "features.csv") : args.features_in;
    const auto readout_out = args.readout_out.empty() ? (args.out_dir / "readout_weights.csv") : args.readout_out;
    const auto log_csv = args.out_dir / "training_log.csv";

    if (rank == 0) std::cout << "Loading features: " << features_path << '\n';
    FeatureDataset ds;
    if (rank == 0) ds = load_feature_csv(features_path, args.output_dim);

    ReadoutTrainConfig cfg;
    cfg.epochs = args.epochs;
    cfg.batch_size = args.batch_size;
    cfg.lr = args.lr;
    cfg.l2 = args.l2;
    cfg.seed = args.seed;
    cfg.standardize = !args.no_standardize;
    auto res = train_softmax_readout(ds, cfg, readout_out, log_csv, rank);
    if (rank == 0) {
        std::cout << "Readout training complete.\n"
                  << "Samples       = " << ds.num_samples() << "\n"
                  << "Feature dim   = " << ds.feature_dim << "\n"
                  << "Final loss    = " << res.final_loss << "\n"
                  << "Train accuracy= " << res.final_accuracy << "\n"
                  << "Readout file  = " << readout_out << "\n";
    }
}

void run_eval_readout(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-eval-readout");
    auto p = make_network_params(args);
    auto res = run_mnist_eval_readout(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                      args.M, args.seed, args.weights_in, args.readout_in, args.backend, rank, size);
    if (rank == 0) {
        std::cout << "MNIST trained-readout evaluation complete.\n"
                  << "Images   = " << res.count << "\n"
                  << "Correct  = " << res.correct << "\n"
                  << "Accuracy = " << res.accuracy << "\n"
                  << "Elapsed  = " << res.elapsed_sec << " s\n";
    }
}


void run_eval_readout_moments(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-eval-readout-moments");
    auto p = make_network_params(args);
    auto res = run_mnist_eval_readout_moments(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                              args.M, args.seed, args.weights_in, args.readout_in, args.backend, rank, size);
    if (rank == 0) {
        std::cout << "MNIST moments-readout evaluation complete.\n"
                  << "Images   = " << res.count << "\n"
                  << "Correct  = " << res.correct << "\n"
                  << "Accuracy = " << res.accuracy << "\n"
                  << "Elapsed  = " << res.elapsed_sec << " s\n";
    }
}


void run_eval_readout_moments3(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-eval-readout-moments3");
    auto p = make_network_params(args);
    auto res = run_mnist_eval_readout_moments3(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                               args.M, args.seed, args.weights_in, args.readout_in, args.backend, rank, size);
    if (rank == 0) {
        std::cout << "MNIST moments3-readout evaluation complete.\n"
                  << "Images   = " << res.count << "\n"
                  << "Correct  = " << res.correct << "\n"
                  << "Accuracy = " << res.accuracy << "\n"
                  << "Elapsed  = " << res.elapsed_sec << " s\n";
    }
}


void run_eval_readout_energy(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-eval-readout-energy");
    auto p = make_network_params(args);
    auto res = run_mnist_eval_readout_energy(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                             args.M, args.seed, args.weights_in, args.readout_in, args.backend, rank, size);
    if (rank == 0) {
        std::cout << "MNIST energy-readout evaluation complete.\n"
                  << "Images   = " << res.count << "\n"
                  << "Correct  = " << res.correct << "\n"
                  << "Accuracy = " << res.accuracy << "\n"
                  << "Elapsed  = " << res.elapsed_sec << " s\n";
    }
}

void run_eval_readout_energy_csv(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_csv_paths(args, "eval-readout-energy-csv");
    auto p = make_network_params(args);
    auto res = run_csv_eval_readout_energy(args.out_dir, args.csv_input, args.csv_labels, args.max_images, args.csv_scale, p,
                                           args.M, args.seed, args.weights_in, args.readout_in, args.backend, rank, size);
    if (rank == 0) {
        std::cout << "CSV energy-readout evaluation complete.\n"
                  << "Samples  = " << res.count << "\n"
                  << "Correct  = " << res.correct << "\n"
                  << "Accuracy = " << res.accuracy << "\n"
                  << "Elapsed  = " << res.elapsed_sec << " s\n";
    }
}

void run_eval_feature_file_mode(const CliArgs& args, int rank) {
    if (rank != 0) return;
    std::filesystem::create_directories(args.out_dir);
    if (args.features_in.empty()) throw std::runtime_error("--features-in is required for mnist-eval-feature-file");
    if (args.readout_in.empty()) throw std::runtime_error("--readout-in is required for mnist-eval-feature-file");
    auto res = evaluate_feature_file_readout(args.features_in, args.readout_in, args.out_dir, args.output_dim);
    std::cout << "Feature-file readout evaluation complete.\n"
              << "Samples  = " << res.count << "\n"
              << "Correct  = " << res.correct << "\n"
              << "Accuracy = " << res.accuracy << "\n";
}

void run_train_k_readout(const CliArgs& args, int rank) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-train-k-readout");
    auto p = make_network_params(args);

    TrainableKConfig cfg;
    cfg.epochs = args.epochs;
    cfg.batch_size = args.batch_size;
    cfg.k_lr = args.k_lr;
    cfg.f_lr = args.f_lr;
    cfg.l2_k = args.l2_k;
    cfg.l2_f = args.l2_f;
    cfg.train_bias = args.train_bias;
    cfg.zero_recurrent_w = args.zero_recurrent_w;
    cfg.seed = args.seed;

    const auto weights_out = args.weights_out.empty() ? (args.out_dir / "thermo_weights_trainable_k.bin") : args.weights_out;
    const auto readout_out = args.readout_out.empty() ? (args.out_dir / "readout_weights.csv") : args.readout_out;

    auto res = run_mnist_train_k_readout(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                         args.weights_in, weights_out, readout_out,
                                         args.sW, args.sK, args.sB, args.sF, cfg, rank);
    if (rank == 0) {
        std::cout << "V5 trainable-K/readout surrogate training complete.\n"
                  << "Samples       = " << res.count << "\n"
                  << "Feature dim   = " << p.num_neurons << "\n"
                  << "Surrogate loss= " << res.final_loss << "\n"
                  << "Surrogate acc = " << res.final_accuracy << "\n"
                  << "Weights file  = " << weights_out << "\n"
                  << "Readout file  = " << readout_out << "\n"
                  << "Elapsed       = " << res.elapsed_sec << " s\n";
    }
}


void run_train_k_readout_energy(const CliArgs& args, int rank) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-train-k-readout-energy");
    auto p = make_network_params(args);

    TrainableKConfig cfg;
    cfg.epochs = args.epochs;
    cfg.batch_size = args.batch_size;
    cfg.k_lr = args.k_lr;
    cfg.f_lr = args.f_lr;
    cfg.l2_k = args.l2_k;
    cfg.l2_f = args.l2_f;
    cfg.train_bias = args.train_bias;
    cfg.zero_recurrent_w = args.zero_recurrent_w;
    cfg.seed = args.seed;

    const auto weights_out = args.weights_out.empty() ? (args.out_dir / "thermo_weights_energy_trainable_k.bin") : args.weights_out;
    const auto readout_out = args.readout_out.empty() ? (args.out_dir / "energy_surrogate_readout_weights.csv") : args.readout_out;

    auto res = run_mnist_train_k_readout_energy(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                                args.weights_in, weights_out, readout_out,
                                                args.sW, args.sK, args.sB, args.sF, cfg, rank);
    if (rank == 0) {
        std::cout << "V9 energy-aware trainable-K/readout surrogate training complete.\n"
                  << "Samples       = " << res.count << "\n"
                  << "Feature dim   = " << (3 * p.num_neurons) << "\n"
                  << "Surrogate loss= " << res.final_loss << "\n"
                  << "Surrogate acc = " << res.final_accuracy << "\n"
                  << "Weights file  = " << weights_out << "\n"
                  << "Surrogate readout file = " << readout_out << "\n"
                  << "Elapsed       = " << res.elapsed_sec << " s\n";
    }
}

void run_train_k_readout_energy_csv(const CliArgs& args, int rank) {
    std::filesystem::create_directories(args.out_dir);
    check_csv_paths(args, "train-k-readout-energy-csv");
    auto p = make_network_params(args);

    TrainableKConfig cfg;
    cfg.epochs = args.epochs;
    cfg.batch_size = args.batch_size;
    cfg.k_lr = args.k_lr;
    cfg.f_lr = args.f_lr;
    cfg.l2_k = args.l2_k;
    cfg.l2_f = args.l2_f;
    cfg.train_bias = args.train_bias;
    cfg.zero_recurrent_w = args.zero_recurrent_w;
    cfg.seed = args.seed;

    const auto weights_out = args.weights_out.empty() ? (args.out_dir / "thermo_weights_energy_trainable_k.bin") : args.weights_out;
    const auto readout_out = args.readout_out.empty() ? (args.out_dir / "energy_surrogate_readout_weights.csv") : args.readout_out;

    auto res = run_csv_train_k_readout_energy(args.out_dir, args.csv_input, args.csv_labels, args.max_images, args.csv_scale, p,
                                              args.weights_in, weights_out, readout_out,
                                              args.sW, args.sK, args.sB, args.sF, cfg, rank);
    if (rank == 0) {
        std::cout << "CSV energy-aware trainable-K/readout surrogate training complete.\n"
                  << "Samples       = " << res.count << "\n"
                  << "Feature dim   = " << (3 * p.num_neurons) << "\n"
                  << "Surrogate loss= " << res.final_loss << "\n"
                  << "Surrogate acc = " << res.final_accuracy << "\n"
                  << "Weights file  = " << weights_out << "\n"
                  << "Surrogate readout file = " << readout_out << "\n"
                  << "Elapsed       = " << res.elapsed_sec << " s\n";
    }
}

void run_cuda_info(const CliArgs&, int rank) {
    if (rank == 0) {
        std::cout << thermo_cuda_build_info() << "\n";
    }
}

void run_repeatability(const CliArgs& args, int rank, int size) {
    std::filesystem::create_directories(args.out_dir);
    check_mnist_paths(args, "mnist-feature-repeatability");
    auto p = make_network_params(args);
    auto res = run_mnist_feature_repeatability(args.out_dir, args.mnist_images, args.mnist_labels, args.max_images, p,
                                               args.M, args.repeats, args.seed, args.weights_in, args.weights_out,
                                               args.sW, args.sK, args.sB, args.sF, args.backend, rank, size);
    if (rank == 0) {
        std::cout << "MNIST feature repeatability complete.\n"
                  << "Images          = " << res.count << "\n"
                  << "Repeats         = " << res.repeats << "\n"
                  << "Within MSE      = " << res.mean_within_mse << "\n"
                  << "Between-image MSE = " << res.between_image_mse << "\n"
                  << "SNR             = " << res.signal_to_noise << "\n"
                  << "Elapsed         = " << res.elapsed_sec << " s\n";
    }
}

} // namespace

int main(int argc, char** argv) {
#if THERMO_USE_MPI
    MPI_Init(&argc, &argv);
#endif
    int rank = 0, size = 1;
#if THERMO_USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
#endif
    try {
        const CliArgs args = parse_args(argc, argv);
#ifdef _OPENMP
        if (args.threads > 0) omp_set_num_threads(args.threads);
#endif
        auto t0 = std::chrono::steady_clock::now();
        if (args.mode == "single") run_single(args, rank, size);
        else if (args.mode == "network-demo") run_network(args, rank, size);
        else if (args.mode == "mnist-forward") run_mnist(args, rank, size);
        else if (args.mode == "mnist-extract-features") run_extract_features(args, rank, size);
        else if (args.mode == "mnist-extract-features-moments") run_extract_features_moments(args, rank, size);
        else if (args.mode == "mnist-extract-features-moments3") run_extract_features_moments3(args, rank, size);
        else if (args.mode == "mnist-extract-features-energy") run_extract_features_energy(args, rank, size);
        else if (args.mode == "extract-features-energy-csv") run_extract_features_energy_csv(args, rank, size);
        else if (args.mode == "mnist-extract-response-spectrum") run_extract_response_spectrum_mnist(args, rank, size);
        else if (args.mode == "extract-response-spectrum-csv") run_extract_response_spectrum_csv(args, rank, size);
        else if (args.mode == "mnist-train-readout") run_train_readout(args, rank);
        else if (args.mode == "mnist-eval-readout") run_eval_readout(args, rank, size);
        else if (args.mode == "mnist-eval-readout-moments") run_eval_readout_moments(args, rank, size);
        else if (args.mode == "mnist-eval-readout-moments3") run_eval_readout_moments3(args, rank, size);
        else if (args.mode == "mnist-eval-readout-energy") run_eval_readout_energy(args, rank, size);
        else if (args.mode == "eval-readout-energy-csv") run_eval_readout_energy_csv(args, rank, size);
        else if (args.mode == "mnist-eval-feature-file") run_eval_feature_file_mode(args, rank);
        else if (args.mode == "mnist-feature-repeatability") run_repeatability(args, rank, size);
        else if (args.mode == "mnist-train-k-readout") run_train_k_readout(args, rank);
        else if (args.mode == "mnist-train-k-readout-energy") run_train_k_readout_energy(args, rank);
        else if (args.mode == "train-k-readout-energy-csv") run_train_k_readout_energy_csv(args, rank);
        else if (args.mode == "cuda-info") run_cuda_info(args, rank);
        else throw std::runtime_error("Unknown --mode: " + args.mode);
        auto t1 = std::chrono::steady_clock::now();
        if (rank == 0) std::cout << "Total elapsed = " << std::chrono::duration<double>(t1 - t0).count() << " s\n";
    } catch (const std::exception& e) {
        std::cerr << "ERROR(rank " << rank << "): " << e.what() << '\n';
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
