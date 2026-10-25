#include "thermo_cuda.hpp"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace thermo {

namespace {

struct DeviceCache {
    int N = 0;
    int D = 0;
    int max_M = 0;
    const double* host_W = nullptr;
    const double* host_K = nullptr;
    const double* host_b = nullptr;
    double* d_W = nullptr;
    double* d_K = nullptr;
    double* d_b = nullptr;
    double* d_image = nullptr;
    double* d_h = nullptr;
    double* d_sum = nullptr;
    double* d_sum_sq = nullptr;
    double* d_sum_cu = nullptr;
    double* d_sum_four = nullptr;
    unsigned long long* d_clip_hits = nullptr; // P1C_DIAGNOSTICS_PATCH_V1
    bool device_selected = false;
    int selected_device = -1;
};

DeviceCache g_cache;

void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << what << " failed: " << cudaGetErrorString(err);
        throw std::runtime_error(oss.str());
    }
}

int ceil_pow2(int x) {
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

int choose_block_threads(int N) {
    int t = ceil_pow2(N);
    if (t < 32) t = 32;
    if (t > 1024) {
        throw std::runtime_error("CUDA backend currently supports --num-neurons <= 1024");
    }
    return t;
}

void release_device_allocations_preserve_selection() {
    // Device allocations belong to the CUDA context selected for this MPI rank.
    // Keep the selected device across cache rebuilds; otherwise rank>0 may rebuild
    // the cache on one GPU and then accidentally run cudaMemset on GPU 0 with
    // pointers allocated on another GPU, which surfaces as "invalid argument".
    int old_device = -1;
    bool have_old_device = (cudaGetDevice(&old_device) == cudaSuccess);
    if (g_cache.device_selected && g_cache.selected_device >= 0) {
        cudaSetDevice(g_cache.selected_device);
    }

    if (g_cache.d_W) cudaFree(g_cache.d_W);
    if (g_cache.d_K) cudaFree(g_cache.d_K);
    if (g_cache.d_b) cudaFree(g_cache.d_b);
    if (g_cache.d_image) cudaFree(g_cache.d_image);
    if (g_cache.d_h) cudaFree(g_cache.d_h);
    if (g_cache.d_sum) cudaFree(g_cache.d_sum);
    if (g_cache.d_sum_sq) cudaFree(g_cache.d_sum_sq);
    if (g_cache.d_sum_cu) cudaFree(g_cache.d_sum_cu);
    if (g_cache.d_sum_four) cudaFree(g_cache.d_sum_four);
    if (g_cache.d_clip_hits) cudaFree(g_cache.d_clip_hits);

    g_cache.N = 0;
    g_cache.D = 0;
    g_cache.max_M = 0;
    g_cache.host_W = nullptr;
    g_cache.host_K = nullptr;
    g_cache.host_b = nullptr;
    g_cache.d_W = nullptr;
    g_cache.d_K = nullptr;
    g_cache.d_b = nullptr;
    g_cache.d_image = nullptr;
    g_cache.d_h = nullptr;
    g_cache.d_sum = nullptr;
    g_cache.d_sum_sq = nullptr;
    g_cache.d_sum_cu = nullptr;
    g_cache.d_sum_four = nullptr;
    g_cache.d_clip_hits = nullptr;

    if (have_old_device && (!g_cache.device_selected || old_device != g_cache.selected_device)) {
        cudaSetDevice(old_device);
    }
}

void free_cache() {
    release_device_allocations_preserve_selection();
    g_cache.device_selected = false;
    g_cache.selected_device = -1;
}

void ensure_device_selected(int mpi_rank) {
    if (g_cache.device_selected) {
        int current = -1;
        cuda_check(cudaGetDevice(&current), "cudaGetDevice");
        if (current != g_cache.selected_device) {
            cuda_check(cudaSetDevice(g_cache.selected_device), "cudaSetDevice cached");
        }
        return;
    }

    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count <= 0) throw std::runtime_error("No CUDA devices were found");

    int device = 0;
    const char* env_dev = std::getenv("THERMO_CUDA_DEVICE");
    if (env_dev && std::strlen(env_dev) > 0) {
        device = std::atoi(env_dev);
    } else {
        device = mpi_rank % count;
    }
    if (device < 0 || device >= count) {
        std::ostringstream oss;
        oss << "Invalid CUDA device " << device << "; visible device count is " << count;
        throw std::runtime_error(oss.str());
    }
    cuda_check(cudaSetDevice(device), "cudaSetDevice");
    g_cache.device_selected = true;
    g_cache.selected_device = device;
}

void ensure_cache(const ThermoNetworkParams& p, const ThermoWeights& w, int M) {
    const bool shape_changed = (g_cache.N != p.num_neurons) || (g_cache.D != p.input_dim) || (g_cache.max_M < M);
    const bool weights_changed = (g_cache.host_W != w.W.data()) || (g_cache.host_K != w.K.data()) || (g_cache.host_b != w.b.data());
    if (!shape_changed && !weights_changed && g_cache.d_W && g_cache.d_K && g_cache.d_b && g_cache.d_image && g_cache.d_h && g_cache.d_sum && g_cache.d_sum_sq && g_cache.d_sum_cu && g_cache.d_sum_four && g_cache.d_clip_hits) return;

    release_device_allocations_preserve_selection();
    g_cache.N = p.num_neurons;
    g_cache.D = p.input_dim;
    g_cache.max_M = M;
    g_cache.host_W = w.W.data();
    g_cache.host_K = w.K.data();
    g_cache.host_b = w.b.data();

    const std::size_t W_bytes = static_cast<std::size_t>(p.num_neurons) * p.num_neurons * sizeof(double);
    const std::size_t K_bytes = static_cast<std::size_t>(p.num_neurons) * p.input_dim * sizeof(double);
    const std::size_t b_bytes = static_cast<std::size_t>(p.num_neurons) * sizeof(double);
    const std::size_t image_bytes = static_cast<std::size_t>(p.input_dim) * sizeof(double);
    const std::size_t N_bytes = static_cast<std::size_t>(p.num_neurons) * sizeof(double);

    cuda_check(cudaMalloc(&g_cache.d_W, W_bytes), "cudaMalloc d_W");
    cuda_check(cudaMalloc(&g_cache.d_K, K_bytes), "cudaMalloc d_K");
    cuda_check(cudaMalloc(&g_cache.d_b, b_bytes), "cudaMalloc d_b");
    cuda_check(cudaMalloc(&g_cache.d_image, image_bytes), "cudaMalloc d_image");
    cuda_check(cudaMalloc(&g_cache.d_h, N_bytes), "cudaMalloc d_h");
    cuda_check(cudaMalloc(&g_cache.d_sum, N_bytes), "cudaMalloc d_sum");
    cuda_check(cudaMalloc(&g_cache.d_sum_sq, N_bytes), "cudaMalloc d_sum_sq");
    cuda_check(cudaMalloc(&g_cache.d_sum_cu, N_bytes), "cudaMalloc d_sum_cu");
    cuda_check(cudaMalloc(&g_cache.d_sum_four, N_bytes), "cudaMalloc d_sum_four");
    cuda_check(cudaMalloc(&g_cache.d_clip_hits, sizeof(unsigned long long)), "cudaMalloc d_clip_hits");

    cuda_check(cudaMemcpy(g_cache.d_W, w.W.data(), W_bytes, cudaMemcpyHostToDevice), "cudaMemcpy W");
    cuda_check(cudaMemcpy(g_cache.d_K, w.K.data(), K_bytes, cudaMemcpyHostToDevice), "cudaMemcpy K");
    cuda_check(cudaMemcpy(g_cache.d_b, w.b.data(), b_bytes, cudaMemcpyHostToDevice), "cudaMemcpy b");
}

__global__ void input_field_kernel(const double* __restrict__ K,
                                   const double* __restrict__ b,
                                   const double* __restrict__ image,
                                   int N,
                                   int D,
                                   double* __restrict__ h) {
    extern __shared__ double sh[];
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    double s = 0.0;
    const std::size_t row = static_cast<std::size_t>(i) * static_cast<std::size_t>(D);
    for (int k = tid; k < D; k += blockDim.x) {
        s += K[row + static_cast<std::size_t>(k)] * image[k];
    }
    sh[tid] = s;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] += sh[tid + stride];
        __syncthreads();
    }
    if (tid == 0) h[i] = b[i] + sh[0];
}

__device__ inline double clip_dev(double x, bool use_clip, double clip_x) {
    if (!use_clip) return x;
    if (x > clip_x) return clip_x;
    if (x < -clip_x) return -clip_x;
    return x;
}

__global__ void simulate_replicas_kernel(const double* __restrict__ W,
                                         const double* __restrict__ h,
                                         int N,
                                         int M,
                                         int Nt,
                                         double J2,
                                         double J4,
                                         double drift_scale,
                                         double noise_scale,
                                         double x0,
                                         bool use_clip,
                                         double clip_x,
                                         unsigned long long seed,
                                         double* __restrict__ sum_x,
                                         double* __restrict__ sum_x_sq,
                                         double* __restrict__ sum_x_cu,
                                         double* __restrict__ sum_x_four,
    unsigned long long* __restrict__ clip_hits) {
    extern __shared__ double sh[];
    double* x = sh;
    double* x_next = sh + N;
    const int m = blockIdx.x;
    const int i = threadIdx.x;

    curandStatePhilox4_32_10_t rng;
    if (i < N) {
        curand_init(seed, static_cast<unsigned long long>(m) * static_cast<unsigned long long>(N) + static_cast<unsigned long long>(i), 0ULL, &rng);
        x[i] = x0;
        x_next[i] = x0;
    }
    __syncthreads();

    for (int n = 0; n < Nt; ++n) {
        if (i < N) {
            double coupling = 0.0;
            const std::size_t row = static_cast<std::size_t>(i) * static_cast<std::size_t>(N);
            for (int j = 0; j < N; ++j) {
                coupling += W[row + static_cast<std::size_t>(j)] * x[j];
            }
            const double xi = clip_dev(x[i], use_clip, clip_x);
            const double drift = -2.0 * J2 * xi - 4.0 * J4 * xi * xi * xi + h[i] + coupling;
            double noise = 0.0;
            if (noise_scale != 0.0) noise = noise_scale * curand_normal_double(&rng);
            double xn = x[i] + drift_scale * drift + noise;
            if (clip_hits && use_clip && (xn > clip_x || xn < -clip_x)) atomicAdd(clip_hits, 1ULL);
            x_next[i] = clip_dev(xn, use_clip, clip_x);
        }
        __syncthreads();
        if (i < N) x[i] = x_next[i];
        __syncthreads();
    }

    if (i < N) {
        const double xi_final = x[i];
        atomicAdd(&sum_x[i], xi_final);
        const double x2_final = xi_final * xi_final;
        if (sum_x_sq) atomicAdd(&sum_x_sq[i], x2_final);
        if (sum_x_cu) atomicAdd(&sum_x_cu[i], x2_final * xi_final);
        if (sum_x_four) atomicAdd(&sum_x_four[i], x2_final * x2_final);
    }
}

} // namespace

bool thermo_cuda_compiled() { return true; }

std::string thermo_cuda_build_info() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        return std::string("CUDA backend compiled, but cudaGetDeviceCount failed: ") + cudaGetErrorString(err);
    }
    std::ostringstream oss;
    oss << "CUDA backend compiled. Visible CUDA devices: " << count;
    for (int d = 0; d < count; ++d) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, d) == cudaSuccess) {
            oss << "\n  device " << d << ": " << prop.name
                << ", cc " << prop.major << "." << prop.minor
                << ", global_mem_GB " << (static_cast<double>(prop.totalGlobalMem) / 1.0e9);
        }
    }
    return oss.str();
}

void thermo_cuda_set_device_for_rank(int mpi_rank) {
    ensure_device_selected(mpi_rank);
}

void thermo_cuda_reset_cache() {
    free_cache();
}

void simulate_image_reset_sampling_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x) {

    if (M <= 0) throw std::runtime_error("M must be positive");
    if (p.num_neurons <= 0 || p.input_dim <= 0) throw std::runtime_error("Bad network dimensions");
    if (static_cast<int>(image.size()) != p.input_dim) throw std::runtime_error("image size does not match input_dim");
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("weights shape does not match network params");
    }

    ensure_device_selected(0);
    ensure_cache(p, w, M);

    const int N = p.num_neurons;
    const int D = p.input_dim;
    const int Nt = p.nt();
    const int input_threads = 256;
    const int sim_threads = choose_block_threads(N);

    cuda_check(cudaMemcpy(g_cache.d_image, image.data(), static_cast<std::size_t>(D) * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy image");
    cuda_check(cudaMemset(g_cache.d_sum, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum");

    input_field_kernel<<<N, input_threads, input_threads * sizeof(double)>>>(g_cache.d_K, g_cache.d_b, g_cache.d_image, N, D, g_cache.d_h);
    cuda_check(cudaGetLastError(), "input_field_kernel launch");

    const std::size_t shmem = static_cast<std::size_t>(2 * N) * sizeof(double);
    simulate_replicas_kernel<<<M, sim_threads, shmem>>>(g_cache.d_W, g_cache.d_h, N, M, Nt,
                                                       p.J2, p.J4, p.drift_scale(), p.noise_scale(),
                                                       p.x0, p.use_clip, p.clip_x,
                                                       static_cast<unsigned long long>(seed), g_cache.d_sum, nullptr, nullptr, nullptr, nullptr);
    cuda_check(cudaGetLastError(), "simulate_replicas_kernel launch");
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    std::vector<double> sum(static_cast<std::size_t>(N), 0.0);
    cuda_check(cudaMemcpy(sum.data(), g_cache.d_sum, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum");

    mean_x.assign(static_cast<std::size_t>(N), 0.0);
    const double invM = 1.0 / static_cast<double>(M);
    for (int i = 0; i < N; ++i) mean_x[static_cast<std::size_t>(i)] = sum[static_cast<std::size_t>(i)] * invM;
}


void simulate_image_reset_sampling_moments_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x) {

    if (M <= 0) throw std::runtime_error("M must be positive");
    if (p.num_neurons <= 0 || p.input_dim <= 0) throw std::runtime_error("Bad network dimensions");
    if (static_cast<int>(image.size()) != p.input_dim) throw std::runtime_error("image size does not match input_dim");
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("weights shape does not match network params");
    }

    ensure_device_selected(0);
    ensure_cache(p, w, M);

    const int N = p.num_neurons;
    const int D = p.input_dim;
    const int Nt = p.nt();
    const int input_threads = 256;
    const int sim_threads = choose_block_threads(N);

    cuda_check(cudaMemcpy(g_cache.d_image, image.data(), static_cast<std::size_t>(D) * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy image");
    cuda_check(cudaMemset(g_cache.d_sum, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum");
    cuda_check(cudaMemset(g_cache.d_sum_sq, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum_sq");

    input_field_kernel<<<N, input_threads, input_threads * sizeof(double)>>>(g_cache.d_K, g_cache.d_b, g_cache.d_image, N, D, g_cache.d_h);
    cuda_check(cudaGetLastError(), "input_field_kernel launch");

    const std::size_t shmem = static_cast<std::size_t>(2 * N) * sizeof(double);
    simulate_replicas_kernel<<<M, sim_threads, shmem>>>(g_cache.d_W, g_cache.d_h, N, M, Nt,
                                                       p.J2, p.J4, p.drift_scale(), p.noise_scale(),
                                                       p.x0, p.use_clip, p.clip_x,
                                                       static_cast<unsigned long long>(seed), g_cache.d_sum, g_cache.d_sum_sq, nullptr, nullptr, nullptr);
    cuda_check(cudaGetLastError(), "simulate_replicas_kernel launch");
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    std::vector<double> sum(static_cast<std::size_t>(N), 0.0);
    std::vector<double> sum_sq(static_cast<std::size_t>(N), 0.0);
    cuda_check(cudaMemcpy(sum.data(), g_cache.d_sum, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum");
    cuda_check(cudaMemcpy(sum_sq.data(), g_cache.d_sum_sq, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum_sq");

    mean_x.assign(static_cast<std::size_t>(N), 0.0);
    var_x.assign(static_cast<std::size_t>(N), 0.0);
    const double invM = 1.0 / static_cast<double>(M);
    for (int i = 0; i < N; ++i) {
        const double mean = sum[static_cast<std::size_t>(i)] * invM;
        const double ex2 = sum_sq[static_cast<std::size_t>(i)] * invM;
        mean_x[static_cast<std::size_t>(i)] = mean;
        var_x[static_cast<std::size_t>(i)] = std::max(0.0, ex2 - mean * mean);
    }
}


void simulate_image_reset_sampling_moments3_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& mean_x,
    std::vector<double>& var_x,
    std::vector<double>& mu3_x) {

    if (M <= 0) throw std::runtime_error("M must be positive");
    if (p.num_neurons <= 0 || p.input_dim <= 0) throw std::runtime_error("Bad network dimensions");
    if (static_cast<int>(image.size()) != p.input_dim) throw std::runtime_error("image size does not match input_dim");
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("weights shape does not match network params");
    }

    ensure_device_selected(0);
    ensure_cache(p, w, M);

    const int N = p.num_neurons;
    const int D = p.input_dim;
    const int Nt = p.nt();
    const int input_threads = 256;
    const int sim_threads = choose_block_threads(N);

    cuda_check(cudaMemcpy(g_cache.d_image, image.data(), static_cast<std::size_t>(D) * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy image");
    cuda_check(cudaMemset(g_cache.d_sum, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum");
    cuda_check(cudaMemset(g_cache.d_sum_sq, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum_sq");
    cuda_check(cudaMemset(g_cache.d_sum_cu, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum_cu");

    input_field_kernel<<<N, input_threads, input_threads * sizeof(double)>>>(g_cache.d_K, g_cache.d_b, g_cache.d_image, N, D, g_cache.d_h);
    cuda_check(cudaGetLastError(), "input_field_kernel launch");

    const std::size_t shmem = static_cast<std::size_t>(2 * N) * sizeof(double);
    simulate_replicas_kernel<<<M, sim_threads, shmem>>>(g_cache.d_W, g_cache.d_h, N, M, Nt,
                                                       p.J2, p.J4, p.drift_scale(), p.noise_scale(),
                                                       p.x0, p.use_clip, p.clip_x,
                                                       static_cast<unsigned long long>(seed), g_cache.d_sum, g_cache.d_sum_sq, g_cache.d_sum_cu, nullptr, nullptr);
    cuda_check(cudaGetLastError(), "simulate_replicas_kernel launch");
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    std::vector<double> sum(static_cast<std::size_t>(N), 0.0);
    std::vector<double> sum_sq(static_cast<std::size_t>(N), 0.0);
    std::vector<double> sum_cu(static_cast<std::size_t>(N), 0.0);
    cuda_check(cudaMemcpy(sum.data(), g_cache.d_sum, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum");
    cuda_check(cudaMemcpy(sum_sq.data(), g_cache.d_sum_sq, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum_sq");
    cuda_check(cudaMemcpy(sum_cu.data(), g_cache.d_sum_cu, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum_cu");

    mean_x.assign(static_cast<std::size_t>(N), 0.0);
    var_x.assign(static_cast<std::size_t>(N), 0.0);
    mu3_x.assign(static_cast<std::size_t>(N), 0.0);
    const double invM = 1.0 / static_cast<double>(M);
    for (int i = 0; i < N; ++i) {
        const double mean = sum[static_cast<std::size_t>(i)] * invM;
        const double ex2 = sum_sq[static_cast<std::size_t>(i)] * invM;
        const double ex3 = sum_cu[static_cast<std::size_t>(i)] * invM;
        const double var = std::max(0.0, ex2 - mean * mean);
        const double mu3 = ex3 - 3.0 * mean * ex2 + 2.0 * mean * mean * mean;
        mean_x[static_cast<std::size_t>(i)] = mean;
        var_x[static_cast<std::size_t>(i)] = var;
        mu3_x[static_cast<std::size_t>(i)] = mu3;
    }
}


void simulate_image_reset_sampling_energy_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& ex1,
    std::vector<double>& ex2,
    std::vector<double>& ex4) {

    if (M <= 0) throw std::runtime_error("M must be positive");
    if (p.num_neurons <= 0 || p.input_dim <= 0) throw std::runtime_error("Bad network dimensions");
    if (static_cast<int>(image.size()) != p.input_dim) throw std::runtime_error("image size does not match input_dim");
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("weights shape does not match network params");
    }

    ensure_device_selected(0);
    ensure_cache(p, w, M);

    const int N = p.num_neurons;
    const int D = p.input_dim;
    const int Nt = p.nt();
    const int input_threads = 256;
    const int sim_threads = choose_block_threads(N);

    cuda_check(cudaMemcpy(g_cache.d_image, image.data(), static_cast<std::size_t>(D) * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy image");
    cuda_check(cudaMemset(g_cache.d_sum, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum");
    cuda_check(cudaMemset(g_cache.d_sum_sq, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum_sq");
    cuda_check(cudaMemset(g_cache.d_sum_four, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum_four");

    input_field_kernel<<<N, input_threads, input_threads * sizeof(double)>>>(g_cache.d_K, g_cache.d_b, g_cache.d_image, N, D, g_cache.d_h);
    cuda_check(cudaGetLastError(), "input_field_kernel launch");

    const std::size_t shmem = static_cast<std::size_t>(2 * N) * sizeof(double);
    simulate_replicas_kernel<<<M, sim_threads, shmem>>>(g_cache.d_W, g_cache.d_h, N, M, Nt,
                                                       p.J2, p.J4, p.drift_scale(), p.noise_scale(),
                                                       p.x0, p.use_clip, p.clip_x,
                                                       static_cast<unsigned long long>(seed),
                                                       g_cache.d_sum, g_cache.d_sum_sq, nullptr, g_cache.d_sum_four, nullptr);
    cuda_check(cudaGetLastError(), "simulate_replicas_kernel launch");
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    std::vector<double> sum(static_cast<std::size_t>(N), 0.0);
    std::vector<double> sum_sq(static_cast<std::size_t>(N), 0.0);
    std::vector<double> sum_four(static_cast<std::size_t>(N), 0.0);
    cuda_check(cudaMemcpy(sum.data(), g_cache.d_sum, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum");
    cuda_check(cudaMemcpy(sum_sq.data(), g_cache.d_sum_sq, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum_sq");
    cuda_check(cudaMemcpy(sum_four.data(), g_cache.d_sum_four, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum_four");

    ex1.assign(static_cast<std::size_t>(N), 0.0);
    ex2.assign(static_cast<std::size_t>(N), 0.0);
    ex4.assign(static_cast<std::size_t>(N), 0.0);
    const double invM = 1.0 / static_cast<double>(M);
    for (int i = 0; i < N; ++i) {
        ex1[static_cast<std::size_t>(i)] = sum[static_cast<std::size_t>(i)] * invM;
        ex2[static_cast<std::size_t>(i)] = sum_sq[static_cast<std::size_t>(i)] * invM;
        ex4[static_cast<std::size_t>(i)] = sum_four[static_cast<std::size_t>(i)] * invM;
    }
}

void simulate_image_reset_sampling_diagnostics_cuda(
    const std::vector<double>& image,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed,
    std::vector<double>& ex1,
    std::vector<double>& ex2,
    std::vector<double>& ex3,
    std::vector<double>& ex4,
    std::uint64_t& clip_hits) {

    if (M <= 0) throw std::runtime_error("M must be positive");
    if (p.num_neurons <= 0 || p.input_dim <= 0) throw std::runtime_error("Bad network dimensions");
    if (static_cast<int>(image.size()) != p.input_dim) throw std::runtime_error("image size does not match input_dim");
    if (w.num_neurons != p.num_neurons || w.input_dim != p.input_dim || w.output_dim != p.output_dim) {
        throw std::runtime_error("weights shape does not match network params");
    }

    ensure_device_selected(0);
    ensure_cache(p, w, M);

    const int N = p.num_neurons;
    const int D = p.input_dim;
    const int Nt = p.nt();
    const int input_threads = 256;
    const int sim_threads = choose_block_threads(N);

    cuda_check(cudaMemcpy(g_cache.d_image, image.data(), static_cast<std::size_t>(D) * sizeof(double), cudaMemcpyHostToDevice), "cudaMemcpy image");
    cuda_check(cudaMemset(g_cache.d_sum, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum");
    cuda_check(cudaMemset(g_cache.d_sum_sq, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum_sq");
    cuda_check(cudaMemset(g_cache.d_sum_four, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum_four");
    cuda_check(cudaMemset(g_cache.d_sum_cu, 0, static_cast<std::size_t>(N) * sizeof(double)), "cudaMemset sum_cu");
    cuda_check(cudaMemset(g_cache.d_clip_hits, 0, sizeof(unsigned long long)), "cudaMemset d_clip_hits");

    input_field_kernel<<<N, input_threads, input_threads * sizeof(double)>>>(g_cache.d_K, g_cache.d_b, g_cache.d_image, N, D, g_cache.d_h);
    cuda_check(cudaGetLastError(), "input_field_kernel launch");

    const std::size_t shmem = static_cast<std::size_t>(2 * N) * sizeof(double);
    simulate_replicas_kernel<<<M, sim_threads, shmem>>>(g_cache.d_W, g_cache.d_h, N, M, Nt,
                                                       p.J2, p.J4, p.drift_scale(), p.noise_scale(),
                                                       p.x0, p.use_clip, p.clip_x,
                                                       static_cast<unsigned long long>(seed),
                                                       g_cache.d_sum, g_cache.d_sum_sq, g_cache.d_sum_cu, g_cache.d_sum_four, g_cache.d_clip_hits);
    cuda_check(cudaGetLastError(), "simulate_replicas_kernel launch");
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    std::vector<double> sum(static_cast<std::size_t>(N), 0.0);
    std::vector<double> sum_sq(static_cast<std::size_t>(N), 0.0);
    std::vector<double> sum_four(static_cast<std::size_t>(N), 0.0);
    std::vector<double> sum_cu(static_cast<std::size_t>(N), 0.0);
    cuda_check(cudaMemcpy(sum.data(), g_cache.d_sum, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum");
    cuda_check(cudaMemcpy(sum_sq.data(), g_cache.d_sum_sq, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum_sq");
    cuda_check(cudaMemcpy(sum_four.data(), g_cache.d_sum_four, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum_four");
    cuda_check(cudaMemcpy(sum_cu.data(), g_cache.d_sum_cu, static_cast<std::size_t>(N) * sizeof(double), cudaMemcpyDeviceToHost), "cudaMemcpy sum_cu");
    unsigned long long raw_clip_hits = 0;
    cuda_check(cudaMemcpy(&raw_clip_hits, g_cache.d_clip_hits, sizeof(raw_clip_hits), cudaMemcpyDeviceToHost), "cudaMemcpy d_clip_hits");
    clip_hits = static_cast<std::uint64_t>(raw_clip_hits);

    ex1.assign(static_cast<std::size_t>(N), 0.0);
    ex2.assign(static_cast<std::size_t>(N), 0.0);
    ex4.assign(static_cast<std::size_t>(N), 0.0);
    ex3.assign(static_cast<std::size_t>(N), 0.0);
    const double invM = 1.0 / static_cast<double>(M);
    for (int i = 0; i < N; ++i) {
        ex1[static_cast<std::size_t>(i)] = sum[static_cast<std::size_t>(i)] * invM;
        ex2[static_cast<std::size_t>(i)] = sum_sq[static_cast<std::size_t>(i)] * invM;
        ex4[static_cast<std::size_t>(i)] = sum_four[static_cast<std::size_t>(i)] * invM;
        ex3[static_cast<std::size_t>(i)] = sum_cu[static_cast<std::size_t>(i)] * invM;
    }
}

} // namespace thermo
