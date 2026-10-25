#include "thermo_single_neuron.hpp"
#include "csv_writer.hpp"
#include "rng.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

#if THERMO_USE_MPI
#include <mpi.h>
#endif

namespace thermo {

namespace {

int local_replica_count(int M_total, int rank, int size) {
    const int base = M_total / size;
    const int rem = M_total % size;
    return base + (rank < rem ? 1 : 0);
}

void allreduce_sum_vector(std::vector<double>& v, int mpi_rank, int mpi_size) {
#if THERMO_USE_MPI
    if (mpi_size > 1) {
        std::vector<double> tmp(v.size(), 0.0);
        MPI_Allreduce(v.data(), tmp.data(), static_cast<int>(v.size()), MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        v.swap(tmp);
    }
#else
    (void)mpi_rank;
    (void)mpi_size;
#endif
}

} // namespace

ResponseStats simulate_single_response_omp_mpi(
    const std::vector<double>& I_values,
    const SingleNeuronParams& p,
    int M_total,
    std::uint64_t seed,
    int mpi_rank,
    int mpi_size,
    int stream_tag) {

    if (M_total <= 1) throw std::runtime_error("M must be larger than 1.");
    const int Ninp = static_cast<int>(I_values.size());
    const int M_local = local_replica_count(M_total, mpi_rank, mpi_size);
    const int Nt = p.nt();

    std::vector<double> local_sum(I_values.size(), 0.0);
    std::vector<double> local_sum2(I_values.size(), 0.0);

#pragma omp parallel for schedule(dynamic)
    for (int ii = 0; ii < Ninp; ++ii) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        GaussianRng rng(make_seed(seed, mpi_rank, tid, ii, M_local, stream_tag));
        const double I = I_values[static_cast<std::size_t>(ii)];
        double sum = 0.0;
        double sum2 = 0.0;

        for (int m = 0; m < M_local; ++m) {
            double x = p.x0;
            for (int n = 0; n < Nt; ++n) {
                const double xi = rng.normal();
                x += p.drift_scale() * single_force(x, I, p) + p.noise_scale() * xi;
                x = clip_value(x, p.use_clip, p.clip_x);
            }
            sum += x;
            sum2 += x * x;
        }
        local_sum[static_cast<std::size_t>(ii)] = sum;
        local_sum2[static_cast<std::size_t>(ii)] = sum2;
    }

    allreduce_sum_vector(local_sum, mpi_rank, mpi_size);
    allreduce_sum_vector(local_sum2, mpi_rank, mpi_size);

    ResponseStats out;
    out.I = I_values;
    out.mean.resize(I_values.size());
    out.stddev.resize(I_values.size());
    out.sem.resize(I_values.size());
    out.ci95.resize(I_values.size());

    for (std::size_t i = 0; i < I_values.size(); ++i) {
        const double mean = local_sum[i] / static_cast<double>(M_total);
        double var = 0.0;
        if (M_total > 1) {
            var = (local_sum2[i] - static_cast<double>(M_total) * mean * mean) / static_cast<double>(M_total - 1);
            if (var < 0.0 && var > -1e-12) var = 0.0;
        }
        const double sd = std::sqrt(std::max(0.0, var));
        const double sem = sd / std::sqrt(static_cast<double>(M_total));
        out.mean[i] = mean;
        out.stddev[i] = sd;
        out.sem[i] = sem;
        out.ci95[i] = 1.96 * sem;
    }
    return out;
}

void save_single_response_csv(
    const std::filesystem::path& path,
    const ResponseStats& quad,
    const ResponseStats& quart,
    int M,
    const SingleNeuronParams& p_quad,
    const SingleNeuronParams& p_quart,
    int mpi_rank) {

    if (mpi_rank != 0) return;
    CsvWriter csv(path);
    csv.row({"case", "I", "mean_x_tf", "std_x_tf", "sem", "ci95", "exact_quadratic_mean_x_tf",
             "error_vs_exact_quadratic", "abs_error_vs_exact_quadratic", "z_error_vs_exact_quadratic",
             "M", "J2", "J4", "mu", "kBT", "dt", "tf", "Nt"});

    for (std::size_t i = 0; i < quad.I.size(); ++i) {
        const double exact = quadratic_exact_mean(quad.I[i], p_quad.J2, p_quad.mu, p_quad.tf);
        const double err = quad.mean[i] - exact;
        const double z = err / (quad.sem[i] + 1.0e-15);
        csv.values("quadratic_J4_0", quad.I[i], quad.mean[i], quad.stddev[i], quad.sem[i], quad.ci95[i],
                   exact, err, std::abs(err), z, M, p_quad.J2, p_quad.J4, p_quad.mu, p_quad.kBT,
                   p_quad.dt, p_quad.tf, p_quad.nt());
    }
    for (std::size_t i = 0; i < quart.I.size(); ++i) {
        csv.values("quartic_J4_1", quart.I[i], quart.mean[i], quart.stddev[i], quart.sem[i], quart.ci95[i],
                   nan_string(), nan_string(), nan_string(), nan_string(), M, p_quart.J2, p_quart.J4,
                   p_quart.mu, p_quart.kBT, p_quart.dt, p_quart.tf, p_quart.nt());
    }
}

void save_single_response_wide_csv(
    const std::filesystem::path& path,
    const ResponseStats& quad,
    const ResponseStats& quart,
    const SingleNeuronParams& p_quad,
    int mpi_rank) {

    if (mpi_rank != 0) return;
    CsvWriter csv(path);
    csv.row({"I", "quad_mean_x_tf", "quad_std_x_tf", "quad_sem", "quad_ci95",
             "quad_exact_mean_x_tf", "quad_error_vs_exact", "quad_abs_error_vs_exact",
             "quartic_mean_x_tf", "quartic_std_x_tf", "quartic_sem", "quartic_ci95"});
    for (std::size_t i = 0; i < quad.I.size(); ++i) {
        const double exact = quadratic_exact_mean(quad.I[i], p_quad.J2, p_quad.mu, p_quad.tf);
        const double err = quad.mean[i] - exact;
        csv.values(quad.I[i], quad.mean[i], quad.stddev[i], quad.sem[i], quad.ci95[i],
                   exact, err, std::abs(err), quart.mean[i], quart.stddev[i], quart.sem[i], quart.ci95[i]);
    }
}

void save_sampling_error_csv(
    const std::filesystem::path& path,
    const std::vector<double>& I_values,
    const SingleNeuronParams& p,
    const std::vector<int>& M_list,
    std::uint64_t seed,
    int mpi_rank,
    int mpi_size) {

    std::vector<std::tuple<int, double, double>> rows;
    for (std::size_t k = 0; k < M_list.size(); ++k) {
        const auto data = simulate_single_response_omp_mpi(I_values, p, M_list[k], seed + 1000ULL * k, mpi_rank, mpi_size, 50 + static_cast<int>(k));
        const double mean_std = std::accumulate(data.stddev.begin(), data.stddev.end(), 0.0) / static_cast<double>(data.stddev.size());
        const double mean_sem = std::accumulate(data.sem.begin(), data.sem.end(), 0.0) / static_cast<double>(data.sem.size());
        rows.emplace_back(M_list[k], mean_std, mean_sem);
    }

    if (mpi_rank == 0) {
        CsvWriter csv(path);
        csv.row({"M", "mean_std_over_inputs", "mean_sem_over_inputs"});
        for (const auto& r : rows) {
            csv.values(std::get<0>(r), std::get<1>(r), std::get<2>(r));
        }
    }
}

void run_single_dt_convergence(
    const std::filesystem::path& out_dir,
    const std::vector<double>& I_values,
    const SingleNeuronParams& base_params,
    int M,
    const std::vector<double>& dt_list,
    std::uint64_t seed,
    int mpi_rank,
    int mpi_size) {

    std::vector<ResponseStats> quartic_curves;
    std::vector<ResponseStats> quadratic_curves;
    quartic_curves.reserve(dt_list.size());
    quadratic_curves.reserve(dt_list.size());

    if (mpi_rank == 0) {
        CsvWriter csv(out_dir / "dt_convergence_response.csv");
        csv.row({"dt", "Nt", "J4", "I", "mean_x_tf", "std_x_tf", "sem", "ci95",
                 "exact_quadratic_mean_x_tf", "error_vs_exact_quadratic", "abs_error_vs_exact_quadratic",
                 "M", "J2", "mu", "kBT", "tf"});
    }

    for (std::size_t d = 0; d < dt_list.size(); ++d) {
        SingleNeuronParams pq = base_params;
        pq.J4 = 0.0;
        pq.dt = dt_list[d];
        SingleNeuronParams pn = base_params;
        pn.J4 = 1.0;
        pn.dt = dt_list[d];

        auto q = simulate_single_response_omp_mpi(I_values, pq, M, seed + 20000ULL + 1000ULL * d, mpi_rank, mpi_size, 80 + static_cast<int>(d));
        auto n = simulate_single_response_omp_mpi(I_values, pn, M, seed + 25000ULL + 1000ULL * d, mpi_rank, mpi_size, 90 + static_cast<int>(d));
        quadratic_curves.push_back(q);
        quartic_curves.push_back(n);

        if (mpi_rank == 0) {
            std::ofstream f(out_dir / "dt_convergence_response.csv", std::ios::app);
            f << std::setprecision(17);
            for (std::size_t i = 0; i < I_values.size(); ++i) {
                const double exact = quadratic_exact_mean(I_values[i], pq.J2, pq.mu, pq.tf);
                const double err = q.mean[i] - exact;
                f << pq.dt << ',' << pq.nt() << ',' << 0.0 << ',' << I_values[i] << ',' << q.mean[i] << ','
                  << q.stddev[i] << ',' << q.sem[i] << ',' << q.ci95[i] << ',' << exact << ',' << err << ','
                  << std::abs(err) << ',' << M << ',' << pq.J2 << ',' << pq.mu << ',' << pq.kBT << ',' << pq.tf << '\n';
            }
            for (std::size_t i = 0; i < I_values.size(); ++i) {
                f << pn.dt << ',' << pn.nt() << ',' << 1.0 << ',' << I_values[i] << ',' << n.mean[i] << ','
                  << n.stddev[i] << ',' << n.sem[i] << ',' << n.ci95[i] << ",nan,nan,nan," << M << ','
                  << pn.J2 << ',' << pn.mu << ',' << pn.kBT << ',' << pn.tf << '\n';
            }
        }
    }

    if (mpi_rank == 0) {
        const auto& finest = quartic_curves.back();
        CsvWriter csv(out_dir / "dt_convergence_summary.csv");
        csv.row({"dt", "Nt", "reference_finest_dt", "max_abs_diff_vs_finest_for_J4_1", "rms_diff_vs_finest_for_J4_1", "M"});
        for (std::size_t d = 0; d < dt_list.size(); ++d) {
            double max_abs = 0.0;
            double ss = 0.0;
            for (std::size_t i = 0; i < I_values.size(); ++i) {
                const double diff = quartic_curves[d].mean[i] - finest.mean[i];
                max_abs = std::max(max_abs, std::abs(diff));
                ss += diff * diff;
            }
            const double rms = std::sqrt(ss / static_cast<double>(I_values.size()));
            csv.values(dt_list[d], SingleNeuronParams{base_params.J2, 1.0, base_params.mu, base_params.kBT, dt_list[d], base_params.tf}.nt(),
                       dt_list.back(), max_abs, rms, M);
        }
    }
}

} // namespace thermo
