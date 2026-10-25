#include "moment_statistics.hpp"

#include <cuda_runtime.h>
#include <curand_kernel.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace thermo {
namespace {

struct DeviceCache {
    int N = 0;
    int D = 0;
    int max_M = 0;
    int selected_device = -1;
    bool device_selected = false;

    const double* host_W = nullptr;
    const double* host_K = nullptr;
    const double* host_b = nullptr;

    double* d_W = nullptr;
    double* d_K = nullptr;
    double* d_b = nullptr;
    double* d_input = nullptr;
    double* d_h = nullptr;
    double* d_final = nullptr;
    unsigned long long* d_clip_counts = nullptr;
    double* d_max_pre = nullptr;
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

int choose_threads(int N) {
    int threads = std::max(32, ceil_pow2(N));
    if (threads > 1024) {
        throw std::runtime_error("CUDA paper-v2 backend supports num_neurons <= 1024");
    }
    return threads;
}

void release_cache_preserve_device() {
    int old_device = -1;
    const bool have_old = cudaGetDevice(&old_device) == cudaSuccess;
    if (g_cache.device_selected && g_cache.selected_device >= 0) {
        cudaSetDevice(g_cache.selected_device);
    }

    if (g_cache.d_W) cudaFree(g_cache.d_W);
    if (g_cache.d_K) cudaFree(g_cache.d_K);
    if (g_cache.d_b) cudaFree(g_cache.d_b);
    if (g_cache.d_input) cudaFree(g_cache.d_input);
    if (g_cache.d_h) cudaFree(g_cache.d_h);
    if (g_cache.d_final) cudaFree(g_cache.d_final);
    if (g_cache.d_clip_counts) cudaFree(g_cache.d_clip_counts);
    if (g_cache.d_max_pre) cudaFree(g_cache.d_max_pre);

    g_cache.N = 0;
    g_cache.D = 0;
    g_cache.max_M = 0;
    g_cache.host_W = nullptr;
    g_cache.host_K = nullptr;
    g_cache.host_b = nullptr;
    g_cache.d_W = nullptr;
    g_cache.d_K = nullptr;
    g_cache.d_b = nullptr;
    g_cache.d_input = nullptr;
    g_cache.d_h = nullptr;
    g_cache.d_final = nullptr;
    g_cache.d_clip_counts = nullptr;
    g_cache.d_max_pre = nullptr;

    if (have_old && (!g_cache.device_selected || old_device != g_cache.selected_device)) {
        cudaSetDevice(old_device);
    }
}

void ensure_device_selected(int mpi_rank) {
    if (g_cache.device_selected) {
        cuda_check(cudaSetDevice(g_cache.selected_device), "cudaSetDevice cached");
        return;
    }

    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count <= 0) throw std::runtime_error("No CUDA devices are visible");

    int device = mpi_rank % count;
    const char* env = std::getenv("THERMO_CUDA_DEVICE");
    if (env && std::strlen(env) > 0) device = std::atoi(env);
    if (device < 0 || device >= count) {
        throw std::runtime_error("Requested CUDA device is outside the visible range");
    }
    cuda_check(cudaSetDevice(device), "cudaSetDevice");
    g_cache.selected_device = device;
    g_cache.device_selected = true;
}

void validate_inputs(
    const std::vector<double>& input,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M) {
    if (M <= 0) throw std::runtime_error("M must be positive");
    if (p.num_neurons <= 0 || p.input_dim <= 0) {
        throw std::runtime_error("Invalid network dimensions");
    }
    if (static_cast<int>(input.size()) != p.input_dim) {
        throw std::runtime_error("input size does not match input_dim");
    }
    if (w.num_neurons != p.num_neurons ||
        w.input_dim != p.input_dim ||
        w.output_dim != p.output_dim) {
        throw std::runtime_error("weights shape does not match network parameters");
    }
    if (p.use_clip && !(p.clip_x > 0.0)) {
        throw std::runtime_error("clip_x must be positive when hard clipping is enabled");
    }
}

void ensure_cache(const ThermoNetworkParams& p, const ThermoWeights& w, int M) {
    ensure_device_selected(0);
    const bool shape_changed =
        g_cache.N != p.num_neurons ||
        g_cache.D != p.input_dim ||
        g_cache.max_M < M;

    if (shape_changed || !g_cache.d_W || !g_cache.d_final) {
        release_cache_preserve_device();
        g_cache.N = p.num_neurons;
        g_cache.D = p.input_dim;
        g_cache.max_M = M;

        const std::size_t W_bytes =
            static_cast<std::size_t>(p.num_neurons) * p.num_neurons * sizeof(double);
        const std::size_t K_bytes =
            static_cast<std::size_t>(p.num_neurons) * p.input_dim * sizeof(double);
        const std::size_t N_bytes =
            static_cast<std::size_t>(p.num_neurons) * sizeof(double);
        const std::size_t D_bytes =
            static_cast<std::size_t>(p.input_dim) * sizeof(double);
        const std::size_t MN =
            static_cast<std::size_t>(M) * p.num_neurons;

        cuda_check(cudaMalloc(&g_cache.d_W, W_bytes), "cudaMalloc d_W");
        cuda_check(cudaMalloc(&g_cache.d_K, K_bytes), "cudaMalloc d_K");
        cuda_check(cudaMalloc(&g_cache.d_b, N_bytes), "cudaMalloc d_b");
        cuda_check(cudaMalloc(&g_cache.d_input, D_bytes), "cudaMalloc d_input");
        cuda_check(cudaMalloc(&g_cache.d_h, N_bytes), "cudaMalloc d_h");
        cuda_check(cudaMalloc(&g_cache.d_final, MN * sizeof(double)), "cudaMalloc d_final");
        cuda_check(cudaMalloc(&g_cache.d_clip_counts, MN * sizeof(unsigned long long)), "cudaMalloc d_clip_counts");
        cuda_check(cudaMalloc(&g_cache.d_max_pre, MN * sizeof(double)), "cudaMalloc d_max_pre");
    }

    const bool weights_changed =
        g_cache.host_W != w.W.data() ||
        g_cache.host_K != w.K.data() ||
        g_cache.host_b != w.b.data();
    if (weights_changed) {
        const std::size_t W_bytes =
            static_cast<std::size_t>(p.num_neurons) * p.num_neurons * sizeof(double);
        const std::size_t K_bytes =
            static_cast<std::size_t>(p.num_neurons) * p.input_dim * sizeof(double);
        const std::size_t N_bytes =
            static_cast<std::size_t>(p.num_neurons) * sizeof(double);
        cuda_check(cudaMemcpy(g_cache.d_W, w.W.data(), W_bytes, cudaMemcpyHostToDevice), "cudaMemcpy W");
        cuda_check(cudaMemcpy(g_cache.d_K, w.K.data(), K_bytes, cudaMemcpyHostToDevice), "cudaMemcpy K");
        cuda_check(cudaMemcpy(g_cache.d_b, w.b.data(), N_bytes, cudaMemcpyHostToDevice), "cudaMemcpy b");
        g_cache.host_W = w.W.data();
        g_cache.host_K = w.K.data();
        g_cache.host_b = w.b.data();
    }
}

__global__ void input_field_kernel(
    const double* __restrict__ K,
    const double* __restrict__ b,
    const double* __restrict__ input,
    int N,
    int D,
    double* __restrict__ h) {
    extern __shared__ double scratch[];
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    double sum = 0.0;
    const std::size_t row = static_cast<std::size_t>(i) * D;
    for (int k = tid; k < D; k += blockDim.x) {
        sum += K[row + static_cast<std::size_t>(k)] * input[k];
    }
    scratch[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    if (tid == 0) h[i] = b[i] + scratch[0];
}

__device__ inline double apply_boundary_device(
    double value,
    bool use_clip,
    double clip_x,
    unsigned long long& clip_count) {
    if (!use_clip) return value;
    if (value > clip_x) {
        ++clip_count;
        return clip_x;
    }
    if (value < -clip_x) {
        ++clip_count;
        return -clip_x;
    }
    return value;
}

__global__ void simulate_final_states_kernel(
    const double* __restrict__ W,
    const double* __restrict__ h,
    int N,
    int Nt,
    double J2,
    double J4,
    double drift_scale,
    double noise_scale,
    double x0,
    bool use_clip,
    double clip_x,
    unsigned long long seed,
    double* __restrict__ final_states,
    unsigned long long* __restrict__ clip_counts,
    double* __restrict__ max_pre_values) {
    extern __shared__ double shared[];
    double* x = shared;
    double* x_next = shared + N;

    const int m = blockIdx.x;
    const int i = threadIdx.x;
    curandStatePhilox4_32_10_t rng;

    unsigned long long local_clips = 0;
    double local_max_pre = 0.0;
    if (i < N) {
        curand_init(
            seed,
            static_cast<unsigned long long>(m) * static_cast<unsigned long long>(N) +
                static_cast<unsigned long long>(i),
            0ULL,
            &rng);
        x[i] = x0;
        x_next[i] = x0;
    }
    __syncthreads();

    for (int n = 0; n < Nt; ++n) {
        if (i < N) {
            const std::size_t row = static_cast<std::size_t>(i) * N;
            double coupling = 0.0;
            for (int j = 0; j < N; ++j) {
                coupling += W[row + static_cast<std::size_t>(j)] * x[j];
            }
            const double xi = use_clip
                                  ? fmax(-clip_x, fmin(clip_x, x[i]))
                                  : x[i];
            const double drift =
                -2.0 * J2 * xi - 4.0 * J4 * xi * xi * xi + h[i] + coupling;
            const double noise = noise_scale == 0.0
                                     ? 0.0
                                     : noise_scale * curand_normal_double(&rng);
            const double pre_boundary = x[i] + drift_scale * drift + noise;
            local_max_pre = fmax(local_max_pre, fabs(pre_boundary));
            x_next[i] = apply_boundary_device(
                pre_boundary, use_clip, clip_x, local_clips);
        }
        __syncthreads();
        if (i < N) x[i] = x_next[i];
        __syncthreads();
    }

    if (i < N) {
        const std::size_t out =
            static_cast<std::size_t>(m) * N + static_cast<std::size_t>(i);
        final_states[out] = x[i];
        clip_counts[out] = local_clips;
        max_pre_values[out] = local_max_pre;
    }
}

} // namespace

bool moment_statistics_cuda_available() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}

void moment_statistics_cuda_set_device_for_rank(int mpi_rank) {
    ensure_device_selected(mpi_rank);
}

void moment_statistics_cuda_reset_cache() {
    release_cache_preserve_device();
    g_cache.device_selected = false;
    g_cache.selected_device = -1;
}

MomentStatistics simulate_moment_statistics_cuda(
    const std::vector<double>& input,
    const ThermoNetworkParams& p,
    const ThermoWeights& w,
    int M,
    std::uint64_t seed) {
    validate_inputs(input, p, w, M);
    ensure_cache(p, w, M);

    const int N = p.num_neurons;
    const int D = p.input_dim;
    const int Nt = p.nt();
    const int input_threads = 256;
    const int sim_threads = choose_threads(N);
    const std::size_t MN = static_cast<std::size_t>(M) * N;

    cuda_check(cudaMemcpy(
                   g_cache.d_input,
                   input.data(),
                   static_cast<std::size_t>(D) * sizeof(double),
                   cudaMemcpyHostToDevice),
               "cudaMemcpy input");

    input_field_kernel<<<N, input_threads, input_threads * sizeof(double)>>>(
        g_cache.d_K,
        g_cache.d_b,
        g_cache.d_input,
        N,
        D,
        g_cache.d_h);
    cuda_check(cudaGetLastError(), "input_field_kernel launch");

    const std::size_t shared_bytes = static_cast<std::size_t>(2 * N) * sizeof(double);
    simulate_final_states_kernel<<<M, sim_threads, shared_bytes>>>(
        g_cache.d_W,
        g_cache.d_h,
        N,
        Nt,
        p.J2,
        p.J4,
        p.drift_scale(),
        p.noise_scale(),
        p.x0,
        p.use_clip,
        p.clip_x,
        static_cast<unsigned long long>(seed),
        g_cache.d_final,
        g_cache.d_clip_counts,
        g_cache.d_max_pre);
    cuda_check(cudaGetLastError(), "simulate_final_states_kernel launch");
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    std::vector<double> final_states(MN, 0.0);
    std::vector<unsigned long long> clip_counts(MN, 0ULL);
    std::vector<double> max_pre_values(MN, 0.0);
    cuda_check(cudaMemcpy(
                   final_states.data(),
                   g_cache.d_final,
                   MN * sizeof(double),
                   cudaMemcpyDeviceToHost),
               "cudaMemcpy final states");
    cuda_check(cudaMemcpy(
                   clip_counts.data(),
                   g_cache.d_clip_counts,
                   MN * sizeof(unsigned long long),
                   cudaMemcpyDeviceToHost),
               "cudaMemcpy clip counts");
    cuda_check(cudaMemcpy(
                   max_pre_values.data(),
                   g_cache.d_max_pre,
                   MN * sizeof(double),
                   cudaMemcpyDeviceToHost),
               "cudaMemcpy max pre values");

    MomentStatistics stats;
    stats.num_neurons = N;
    stats.replicas = M;
    stats.ex1.assign(static_cast<std::size_t>(N), 0.0);
    stats.ex2.assign(static_cast<std::size_t>(N), 0.0);
    stats.ex3.assign(static_cast<std::size_t>(N), 0.0);
    stats.ex4.assign(static_cast<std::size_t>(N), 0.0);
    stats.total_updates =
        static_cast<std::uint64_t>(M) *
        static_cast<std::uint64_t>(N) *
        static_cast<std::uint64_t>(Nt);

    for (int m = 0; m < M; ++m) {
        const std::size_t offset = static_cast<std::size_t>(m) * N;
        for (int i = 0; i < N; ++i) {
            const std::size_t idx = offset + static_cast<std::size_t>(i);
            const double x = final_states[idx];
            const double x2 = x * x;
            stats.ex1[static_cast<std::size_t>(i)] += x;
            stats.ex2[static_cast<std::size_t>(i)] += x2;
            stats.ex3[static_cast<std::size_t>(i)] += x2 * x;
            stats.ex4[static_cast<std::size_t>(i)] += x2 * x2;
            stats.clip_events += static_cast<std::uint64_t>(clip_counts[idx]);
            stats.max_abs_pre_boundary =
                std::max(stats.max_abs_pre_boundary, max_pre_values[idx]);
            stats.max_abs_final = std::max(stats.max_abs_final, std::abs(x));
        }
    }

    const double invM = 1.0 / static_cast<double>(M);
    for (int i = 0; i < N; ++i) {
        stats.ex1[static_cast<std::size_t>(i)] *= invM;
        stats.ex2[static_cast<std::size_t>(i)] *= invM;
        stats.ex3[static_cast<std::size_t>(i)] *= invM;
        stats.ex4[static_cast<std::size_t>(i)] *= invM;
    }
    return stats;
}

} // namespace thermo
