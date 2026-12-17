#include "experiments/ExperimentRunner.h"

#include "adaptive/LMSFilter.h"
#include "adaptive/RLSFilter.h"
#include "data/DataReader.h"
#include "detector/QRSDetector.h"
#include "filters/Preprocessor.h"
#include "metrics/Metrics.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <vector>

namespace fetal_ecg {

namespace {

// Generate a synthetic ECG-like pulse train (P-QRS-T Gaussian sum) at given heart rate.
std::vector<double> generate_synthetic_ecg(
    std::size_t num_samples,
    double fs,
    double hr_bpm,
    double amplitude,
    double phase_offset_s
) {
    const double period = 60.0 / hr_bpm;
    std::vector<double> sig(num_samples, 0.0);

    for (std::size_t n = 0; n < num_samples; ++n) {
        const double t = static_cast<double>(n) / fs + phase_offset_s;
        double phase = std::fmod(t, period);
        if (phase < 0.0) phase += period;
        const double dt = phase - 0.25 * period;

        const double p_wave = 0.12 * std::exp(-std::pow((dt + 0.14) / 0.025, 2.0));
        const double q_wave = -0.15 * std::exp(-std::pow((dt + 0.022) / 0.008, 2.0));
        const double r_wave = 1.00 * std::exp(-std::pow(dt / 0.011, 2.0));
        const double s_wave = -0.25 * std::exp(-std::pow((dt - 0.024) / 0.009, 2.0));
        const double t_wave = 0.28 * std::exp(-std::pow((dt - 0.18) / 0.045, 2.0));

        sig[n] = amplitude * (p_wave + q_wave + r_wave + s_wave + t_wave);
    }
    return Preprocessor::remove_dc(sig);
}

std::vector<double> apply_fir(const std::vector<double>& x, const std::vector<double>& h) {
    const std::size_t N = x.size();
    const std::size_t M = h.size();
    std::vector<double> y(N, 0.0);
    for (std::size_t n = 0; n < N; ++n) {
        double acc = 0.0;
        const std::size_t max_k = std::min(n + 1, M);
        for (std::size_t k = 0; k < max_k; ++k) {
            acc += h[k] * x[n - k];
        }
        y[n] = acc;
    }
    return y;
}

double weight_l2_error(const std::vector<double>& w, const std::vector<double>& h_true) {
    double sum_sq = 0.0;
    const std::size_t L = std::max(w.size(), h_true.size());
    for (std::size_t i = 0; i < L; ++i) {
        const double wi = (i < w.size()) ? w[i] : 0.0;
        const double hi = (i < h_true.size()) ? h_true[i] : 0.0;
        const double diff = wi - hi;
        sum_sq += diff * diff;
    }
    return std::sqrt(sum_sq);
}

struct LoadedChannelData {
    double fs = 250.0;
    std::vector<double> time_s;
    std::vector<double> d_abd;
    std::vector<double> f_true;
    std::vector<double> m_abd;
    std::vector<double> v_abd;
    std::vector<double> x_ref34;
    std::vector<double> x_ref33;
};

LoadedChannelData load_fecgsyndb_csv(const std::string& path) {
    auto ds = DataReader::load_csv(path, 250.0);
    LoadedChannelData out;
    out.fs = ds.sample_rate_hz;
    out.time_s = ds.get_column("time_s");
    out.d_abd = Preprocessor::remove_dc(ds.get_column("d_abd"));
    out.f_true = Preprocessor::remove_dc(ds.get_column("f_true"));
    out.m_abd = Preprocessor::remove_dc(ds.get_column("m_abd"));
    out.v_abd = Preprocessor::remove_dc(ds.get_column("v_abd"));
    out.x_ref34 = Preprocessor::remove_dc(ds.get_column("x_ref34"));
    out.x_ref33 = Preprocessor::remove_dc(ds.get_column("x_ref33"));
    return out;
}

AdaptiveFilterResult run_lms_timed(
    const LMSConfig& cfg,
    const std::vector<double>& d,
    const std::vector<std::vector<double>>& refs,
    int repeats = 3
) {
    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(repeats));
    AdaptiveFilterResult last_res;
    for (int r = 0; r < repeats; ++r) {
        LMSFilter filt(cfg);
        last_res = filt.process(d, refs);
        times.push_back(last_res.elapsed_ms);
    }
    std::sort(times.begin(), times.end());
    last_res.elapsed_ms = times[times.size() / 2];
    return last_res;
}

AdaptiveFilterResult run_rls_timed(
    const RLSConfig& cfg,
    const std::vector<double>& d,
    const std::vector<std::vector<double>>& refs,
    int repeats = 3
) {
    std::vector<double> times;
    times.reserve(static_cast<std::size_t>(repeats));
    AdaptiveFilterResult last_res;
    for (int r = 0; r < repeats; ++r) {
        RLSFilter filt(cfg);
        last_res = filt.process(d, refs);
        times.push_back(last_res.elapsed_ms);
    }
    std::sort(times.begin(), times.end());
    last_res.elapsed_ms = times[times.size() / 2];
    return last_res;
}

std::vector<double> subsample_vec(const std::vector<double>& v, std::size_t stride) {
    std::vector<double> out;
    out.reserve((v.size() + stride - 1) / stride);
    for (std::size_t i = 0; i < v.size(); i += stride) {
        out.push_back(v[i]);
    }
    return out;
}

void write_text_file(const std::string& path, const std::string& content) {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream ofs(path);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open log file for writing: " + path);
    }
    ofs << content;
}

} // namespace

ExperimentRunner::ExperimentRunner(const std::string& project_root)
    : project_root_(project_root) {}

bool ExperimentRunner::run_data_reader_test() const {
    std::cout << "\n==========================================================\n";
    std::cout << " [Module Test] DataReader & FECGSYNDB CSV Validation\n";
    std::cout << "==========================================================\n";

    const std::vector<std::string> files = {
        (std::filesystem::path(project_root_) / "data/processed/sub01_snr06dB_l1_c0_ch20_60s.csv").string(),
        (std::filesystem::path(project_root_) / "data/processed/sub01_snr06dB_l1_c0_ch21_60s.csv").string()
    };

    const std::vector<std::string> required = {
        "time_s", "d_abd", "f_true", "m_abd", "v_abd", "x_ref34", "x_ref33"
    };

    bool all_ok = true;
    for (const auto& path : files) {
        try {
            auto ds = DataReader::load_csv(path);
            std::string err;
            if (!DataReader::validate_dataset(ds, required, &err)) {
                std::cerr << "[FAIL] Validation failed for " << path << ": " << err << "\n";
                all_ok = false;
                continue;
            }
            const auto& d = ds.get_column("d_abd");
            const auto& f = ds.get_column("f_true");
            const auto& r34 = ds.get_column("x_ref34");
            const auto& r33 = ds.get_column("x_ref33");
            const auto metrics = Metrics::evaluate_simulation(d, d, f, 0, d.size());

            std::cout << "[PASS] Loaded: " << std::filesystem::path(path).filename().string() << "\n"
                      << "       Samples=" << ds.num_samples()
                      << ", Fs=" << std::fixed << std::setprecision(1) << ds.sample_rate_hz << " Hz"
                      << ", Columns=" << ds.column_names.size() << "\n"
                      << "       P(x_ref34)=" << std::setprecision(5) << Preprocessor::signal_power(r34)
                      << ", P(x_ref33)=" << Preprocessor::signal_power(r33)
                      << ", SNR_in=" << std::setprecision(2) << metrics.snr_in_db << " dB\n";
        } catch (const std::exception& ex) {
            std::cerr << "[FAIL] Exception loading " << path << ": " << ex.what() << "\n";
            all_ok = false;
        }
    }
    return all_ok;
}

bool ExperimentRunner::run_experiment0_synthetic() const {
    std::cout << "\n==========================================================\n";
    std::cout << " [Experiment 0] Synthetic Signal Validation (LMS & RLS)\n";
    std::cout << "==========================================================\n";

    constexpr double kFs = 250.0;
    constexpr std::size_t kSamples = 5000;
    constexpr std::size_t kEvalStart = 1250;
    constexpr std::size_t kOrder = 8;

    const auto x1 = generate_synthetic_ecg(kSamples, kFs, 75.0, 1.20, 0.00);
    const auto x2 = generate_synthetic_ecg(kSamples, kFs, 75.0, 0.90, 0.03);
    const auto f_true = generate_synthetic_ecg(kSamples, kFs, 143.0, 0.25, 0.11);

    const std::vector<double> h1_true = {0.35, 0.85, -0.45, 0.25, -0.15, 0.08, 0.0, 0.0};
    const auto m_single = apply_fir(x1, h1_true);

    std::mt19937 rng(42);
    std::normal_distribution<double> noise_dist(0.0, 0.015);
    std::vector<double> v_noise(kSamples, 0.0);
    for (std::size_t n = 0; n < kSamples; ++n) {
        v_noise[n] = noise_dist(rng);
    }

    std::vector<double> d_single(kSamples, 0.0);
    std::vector<double> time_s(kSamples, 0.0);
    for (std::size_t n = 0; n < kSamples; ++n) {
        time_s[n] = static_cast<double>(n) / kFs;
        d_single[n] = m_single[n] + f_true[n] + v_noise[n];
    }

    const double px1 = Preprocessor::signal_power(x1);
    const double mu_max_avg = 2.0 / (static_cast<double>(kOrder) * px1);
    const double mu_lms = 0.015 * mu_max_avg;

    LMSConfig lms_cfg{kOrder, 1, mu_lms};
    LMSFilter lms(lms_cfg);
    auto lms_res = lms.process(d_single, x1);
    auto lms_m = Metrics::evaluate_simulation(d_single, lms_res.error_e, f_true, kEvalStart, kSamples);
    const double lms_w_err = weight_l2_error(lms_res.final_weights, h1_true);
    const std::size_t lms_conv = Metrics::estimate_convergence_samples(lms_res.error_e, f_true, 250, 0.50, 250);

    RLSConfig rls_cfg{kOrder, 1, 0.999, 0.01};
    RLSFilter rls(rls_cfg);
    auto rls_res = rls.process(d_single, x1);
    auto rls_m = Metrics::evaluate_simulation(d_single, rls_res.error_e, f_true, kEvalStart, kSamples);
    const double rls_w_err = weight_l2_error(rls_res.final_weights, h1_true);
    const std::size_t rls_conv = Metrics::estimate_convergence_samples(rls_res.error_e, f_true, 250, 0.50, 250);

    const std::vector<double> h2_true = {-0.30, 0.60, 0.20, -0.10, 0.05, 0.0, 0.0, 0.0};
    const auto m2 = apply_fir(x2, h2_true);
    std::vector<double> d_dual(kSamples, 0.0);
    for (std::size_t n = 0; n < kSamples; ++n) {
        d_dual[n] = m_single[n] + m2[n] + f_true[n] + v_noise[n];
    }
    std::vector<double> h_dual_true = h1_true;
    h_dual_true.insert(h_dual_true.end(), h2_true.begin(), h2_true.end());

    const double px_total = px1 + Preprocessor::signal_power(x2);
    LMSConfig lms2_cfg{kOrder, 2, 0.012 * (2.0 / (static_cast<double>(kOrder) * px_total))};
    LMSFilter lms2(lms2_cfg);
    auto lms2_res = lms2.process(d_dual, std::vector<std::vector<double>>{x1, x2});
    auto lms2_m = Metrics::evaluate_simulation(d_dual, lms2_res.error_e, f_true, kEvalStart, kSamples);
    const double lms2_w_err = weight_l2_error(lms2_res.final_weights, h_dual_true);
    const std::size_t lms2_conv = Metrics::estimate_convergence_samples(lms2_res.error_e, f_true, 250, 0.50, 250);

    RLSConfig rls2_cfg{kOrder, 2, 0.999, 0.01};
    RLSFilter rls2(rls2_cfg);
    auto rls2_res = rls2.process(d_dual, std::vector<std::vector<double>>{x1, x2});
    auto rls2_m = Metrics::evaluate_simulation(d_dual, rls2_res.error_e, f_true, kEvalStart, kSamples);
    const double rls2_w_err = weight_l2_error(rls2_res.final_weights, h_dual_true);
    const std::size_t rls2_conv = Metrics::estimate_convergence_samples(rls2_res.error_e, f_true, 250, 0.50, 250);

    auto print_row = [](const std::string& name, const SignalMetrics& m, double w_err,
                        std::size_t conv, const AdaptiveFilterResult& r) {
        std::cout << std::left << std::setw(14) << name
                  << std::right << std::fixed
                  << std::setw(10) << std::setprecision(2) << m.snr_in_db
                  << std::setw(10) << std::setprecision(2) << m.snr_out_db
                  << std::setw(10) << std::setprecision(2) << m.snr_improvement_db
                  << std::setw(10) << std::setprecision(5) << m.rmse
                  << std::setw(10) << std::setprecision(4) << m.correlation
                  << std::setw(11) << std::setprecision(4) << w_err
                  << std::setw(10) << conv
                  << std::setw(10) << std::setprecision(3) << r.elapsed_ms
                  << std::setw(10) << r.memory_bytes << "\n";
    };

    print_row("1-Ref LMS", lms_m, lms_w_err, lms_conv, lms_res);
    print_row("1-Ref RLS", rls_m, rls_w_err, rls_conv, rls_res);
    print_row("2-Ref LMS", lms2_m, lms2_w_err, lms2_conv, lms2_res);
    print_row("2-Ref RLS", rls2_m, rls2_w_err, rls2_conv, rls2_res);

    const std::string out_csv =
        (std::filesystem::path(project_root_) / "results/csv/exp0_synthetic.csv").string();
    DataReader::save_csv(
        out_csv,
        {"time_s", "d_mixed", "f_true", "m_true", "x_ref1", "e_lms", "e_rls"},
        {time_s, d_single, f_true, m_single, x1, lms_res.error_e, rls_res.error_e}
    );

    const bool ok =
        !lms_res.diverged && !rls_res.diverged &&
        !lms2_res.diverged && !rls2_res.diverged &&
        lms_m.snr_improvement_db > 15.0 &&
        rls_m.snr_improvement_db > 18.0 &&
        lms2_m.snr_improvement_db > 15.0 &&
        rls2_m.snr_improvement_db > 18.0 &&
        lms_m.correlation > 0.92 &&
        rls_m.correlation > 0.95;

    std::cout << (ok ? "[PASS]" : "[FAIL]") << " Experiment 0 synthetic validation.\n";
    return ok;
}

bool ExperimentRunner::run_fecgsyndb_benchmarks() const {
    const std::filesystem::path root(project_root_);
    const std::filesystem::path csv_dir = root / "results/csv";
    const std::filesystem::path log_path = root / "results/logs/benchmark_summary.txt";
    std::filesystem::create_directories(csv_dir);

    std::ostringstream log;
    auto log_print = [&](const std::string& s) {
        std::cout << s;
        log << s;
    };

    // Load baseline moderate-noise Ch 20 (primary) and Ch 21 (secondary)
    const auto ch20_06 = load_fecgsyndb_csv((root / "data/processed/sub01_snr06dB_l1_c0_ch20_60s.csv").string());
    const auto ch21_06 = load_fecgsyndb_csv((root / "data/processed/sub01_snr06dB_l1_c0_ch21_60s.csv").string());

    const std::size_t N = ch20_06.d_abd.size();
    const std::size_t eval_start = 1250; // Exclude first 5.0 s transient @ 250 Hz
    const double px34 = Preprocessor::signal_power(ch20_06.x_ref34);
    const double px33 = Preprocessor::signal_power(ch20_06.x_ref33);

    {
        std::ostringstream ss;
        ss << "=====================================================================\n"
           << " FECGSYNDB Benchmark Suite (Exp 1, 2, 3, 4 & 4B Noise-Level Tests)\n"
           << "=====================================================================\n"
           << "Primary Record  : sub01_snr06dB_l1_c0, Ch 20 (60s, N=" << N << ", Fs=" << ch20_06.fs << " Hz)\n"
           << "Secondary Record: sub01_snr06dB_l1_c0, Ch 21 (stronger maternal masking)\n"
           << "Steady-State Eval Window: [" << eval_start << ", " << N << ") = [5.0 s, 60.0 s)\n"
           << std::fixed << std::setprecision(5)
           << "Ref Power       : P(x_ref34)=" << px34 << ", P(x_ref33)=" << px33 << "\n\n";
        log_print(ss.str());
    }

    const std::vector<std::size_t> orders = {8, 16, 32, 64};

    // =========================================================================
    // Experiment 1: Single-Ref LMS Parameter Sweep (Order M x Step Ratio alpha)
    // =========================================================================
    log_print("--- [Experiment 1] Single-Ref LMS Parameter Sweep (Ch 20, Ref=Ch34) ---\n");
    const std::vector<double> alpha_grid = {0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20};

    std::vector<double> exp1_M, exp1_alpha, exp1_mu, exp1_div, exp1_snr_in, exp1_snr_out,
        exp1_dsnr, exp1_rmse, exp1_corr, exp1_conv, exp1_ms, exp1_mem;

    // Best alpha per order for Experiment 3
    std::vector<double> best_lms_mu_per_order(orders.size(), 0.0);
    std::vector<double> best_lms_snr_per_order(orders.size(), -1e9);

    for (std::size_t oi = 0; oi < orders.size(); ++oi) {
        const std::size_t M = orders[oi];
        const double mu_max = 2.0 / (static_cast<double>(M) * px34);
        for (double alpha : alpha_grid) {
            const double mu = alpha * mu_max;
            LMSConfig cfg{M, 1, mu};
            auto res = run_lms_timed(cfg, ch20_06.d_abd, {ch20_06.x_ref34}, 1);

            double snr_in = 0.0, snr_out = -99.0, dsnr = -99.0, rmse = 99.0, corr = 0.0;
            std::size_t conv = N;
            if (!res.diverged) {
                auto m = Metrics::evaluate_simulation(ch20_06.d_abd, res.error_e, ch20_06.f_true, eval_start, N);
                snr_in = m.snr_in_db;
                snr_out = m.snr_out_db;
                dsnr = m.snr_improvement_db;
                rmse = m.rmse;
                corr = m.correlation;
                conv = Metrics::estimate_convergence_samples(res.error_e, ch20_06.f_true, 250, 0.25, 250);
                if (snr_out > best_lms_snr_per_order[oi]) {
                    best_lms_snr_per_order[oi] = snr_out;
                    best_lms_mu_per_order[oi] = mu;
                }
            } else {
                auto m0 = Metrics::evaluate_simulation(ch20_06.d_abd, ch20_06.d_abd, ch20_06.f_true, eval_start, N);
                snr_in = m0.snr_in_db;
            }

            exp1_M.push_back(static_cast<double>(M));
            exp1_alpha.push_back(alpha);
            exp1_mu.push_back(mu);
            exp1_div.push_back(res.diverged ? 1.0 : 0.0);
            exp1_snr_in.push_back(snr_in);
            exp1_snr_out.push_back(snr_out);
            exp1_dsnr.push_back(dsnr);
            exp1_rmse.push_back(rmse);
            exp1_corr.push_back(corr);
            exp1_conv.push_back(static_cast<double>(conv));
            exp1_ms.push_back(res.elapsed_ms);
            exp1_mem.push_back(static_cast<double>(res.memory_bytes));
        }

        std::ostringstream ss;
        ss << "  M=" << std::setw(2) << M
           << " -> best mu=" << std::fixed << std::setprecision(6) << best_lms_mu_per_order[oi]
           << ", best SNR_out=" << std::setprecision(2) << best_lms_snr_per_order[oi] << " dB\n";
        log_print(ss.str());
    }

    DataReader::save_csv(
        (csv_dir / "exp1_lms_sweep.csv").string(),
        {"order_M", "alpha_ratio", "mu", "diverged", "snr_in_db", "snr_out_db",
         "snr_imp_db", "rmse", "correlation", "conv_samples", "elapsed_ms", "memory_bytes"},
        {exp1_M, exp1_alpha, exp1_mu, exp1_div, exp1_snr_in, exp1_snr_out,
         exp1_dsnr, exp1_rmse, exp1_corr, exp1_conv, exp1_ms, exp1_mem}
    );

    // Save LMS convergence curves at M = 16 for multiple step sizes
    {
        const std::size_t M_conv = 16;
        const double mu_max = 2.0 / (static_cast<double>(M_conv) * px34);
        const std::vector<double> conv_alphas = {0.002, 0.01, 0.05, 0.15};
        std::vector<std::string> headers = {"time_s"};
        std::vector<std::vector<double>> cols = {subsample_vec(ch20_06.time_s, 10)};
        for (double a : conv_alphas) {
            LMSFilter f({M_conv, 1, a * mu_max});
            auto r = f.process(ch20_06.d_abd, ch20_06.x_ref34);
            auto mse = Metrics::moving_mse(r.error_e, ch20_06.f_true, 250);
            std::ostringstream h;
            h << "mse_alpha_" << a;
            headers.push_back(h.str());
            cols.push_back(subsample_vec(mse, 10));
        }
        DataReader::save_csv((csv_dir / "exp1_lms_convergence.csv").string(), headers, cols);
    }

    // =========================================================================
    // Experiment 2: Single-Ref RLS Parameter Sweep (Order M x lambda, + delta)
    // =========================================================================
    log_print("\n--- [Experiment 2] Single-Ref RLS Parameter Sweep (Ch 20, Ref=Ch34) ---\n");
    const std::vector<double> lambda_grid = {0.98, 0.99, 0.995, 0.999, 0.9999};
    constexpr double kDefaultDelta = 0.01;

    std::vector<double> exp2_M, exp2_lam, exp2_delta, exp2_div, exp2_snr_in, exp2_snr_out,
        exp2_dsnr, exp2_rmse, exp2_corr, exp2_conv, exp2_ms, exp2_mem;

    std::vector<double> best_rls_lam_per_order(orders.size(), 0.999);
    std::vector<double> best_rls_snr_per_order(orders.size(), -1e9);

    for (std::size_t oi = 0; oi < orders.size(); ++oi) {
        const std::size_t M = orders[oi];
        for (double lam : lambda_grid) {
            RLSConfig cfg{M, 1, lam, kDefaultDelta};
            auto res = run_rls_timed(cfg, ch20_06.d_abd, {ch20_06.x_ref34}, 1);

            double snr_in = 0.0, snr_out = -99.0, dsnr = -99.0, rmse = 99.0, corr = 0.0;
            std::size_t conv = N;
            if (!res.diverged) {
                auto m = Metrics::evaluate_simulation(ch20_06.d_abd, res.error_e, ch20_06.f_true, eval_start, N);
                snr_in = m.snr_in_db;
                snr_out = m.snr_out_db;
                dsnr = m.snr_improvement_db;
                rmse = m.rmse;
                corr = m.correlation;
                conv = Metrics::estimate_convergence_samples(res.error_e, ch20_06.f_true, 250, 0.25, 250);
                if (snr_out > best_rls_snr_per_order[oi]) {
                    best_rls_snr_per_order[oi] = snr_out;
                    best_rls_lam_per_order[oi] = lam;
                }
            }

            exp2_M.push_back(static_cast<double>(M));
            exp2_lam.push_back(lam);
            exp2_delta.push_back(kDefaultDelta);
            exp2_div.push_back(res.diverged ? 1.0 : 0.0);
            exp2_snr_in.push_back(snr_in);
            exp2_snr_out.push_back(snr_out);
            exp2_dsnr.push_back(dsnr);
            exp2_rmse.push_back(rmse);
            exp2_corr.push_back(corr);
            exp2_conv.push_back(static_cast<double>(conv));
            exp2_ms.push_back(res.elapsed_ms);
            exp2_mem.push_back(static_cast<double>(res.memory_bytes));
        }

        std::ostringstream ss;
        ss << "  M=" << std::setw(2) << M
           << " -> best lambda=" << std::fixed << std::setprecision(4) << best_rls_lam_per_order[oi]
           << ", best SNR_out=" << std::setprecision(2) << best_rls_snr_per_order[oi] << " dB\n";
        log_print(ss.str());
    }

    DataReader::save_csv(
        (csv_dir / "exp2_rls_sweep.csv").string(),
        {"order_M", "lambda", "delta", "diverged", "snr_in_db", "snr_out_db",
         "snr_imp_db", "rmse", "correlation", "conv_samples", "elapsed_ms", "memory_bytes"},
        {exp2_M, exp2_lam, exp2_delta, exp2_div, exp2_snr_in, exp2_snr_out,
         exp2_dsnr, exp2_rmse, exp2_corr, exp2_conv, exp2_ms, exp2_mem}
    );

    // RLS covariance initialization delta sensitivity (M = 16, lambda = 0.9999)
    {
        const std::vector<double> delta_grid = {0.0001, 0.001, 0.01, 0.1, 1.0, 10.0};
        std::vector<double> d_vals, d_snr_out, d_dsnr, d_rmse, d_corr, d_conv;
        for (double delta : delta_grid) {
            RLSFilter f({16, 1, 0.9999, delta});
            auto r = f.process(ch20_06.d_abd, ch20_06.x_ref34);
            auto m = Metrics::evaluate_simulation(ch20_06.d_abd, r.error_e, ch20_06.f_true, eval_start, N);
            auto conv = Metrics::estimate_convergence_samples(r.error_e, ch20_06.f_true, 250, 0.25, 250);
            d_vals.push_back(delta);
            d_snr_out.push_back(m.snr_out_db);
            d_dsnr.push_back(m.snr_improvement_db);
            d_rmse.push_back(m.rmse);
            d_corr.push_back(m.correlation);
            d_conv.push_back(static_cast<double>(conv));
        }
        DataReader::save_csv(
            (csv_dir / "exp2_rls_delta.csv").string(),
            {"delta", "snr_out_db", "snr_imp_db", "rmse", "correlation", "conv_samples"},
            {d_vals, d_snr_out, d_dsnr, d_rmse, d_corr, d_conv}
        );
    }

    // RLS convergence curves at M = 16 across lambda
    {
        std::vector<std::string> headers = {"time_s"};
        std::vector<std::vector<double>> cols = {subsample_vec(ch20_06.time_s, 10)};
        for (double lam : lambda_grid) {
            RLSFilter f({16, 1, lam, kDefaultDelta});
            auto r = f.process(ch20_06.d_abd, ch20_06.x_ref34);
            auto mse = Metrics::moving_mse(r.error_e, ch20_06.f_true, 250);
            std::ostringstream h;
            h << "mse_lam_" << lam;
            headers.push_back(h.str());
            cols.push_back(subsample_vec(mse, 10));
        }
        DataReader::save_csv((csv_dir / "exp2_rls_convergence.csv").string(), headers, cols);
    }

    // =========================================================================
    // Experiment 3: Fair LMS vs RLS Comparison Across Orders M = 8, 16, 32, 64
    // =========================================================================
    log_print("\n--- [Experiment 3] Fair LMS vs RLS Comparison (Ch 20, 1-Ref Ch34, 3-run median timing) ---\n");
    {
        std::ostringstream hdr;
        hdr << std::left << std::setw(12) << "Algo"
            << std::right << std::setw(5) << "M"
            << std::setw(10) << "Param"
            << std::setw(9) << "SNR_in"
            << std::setw(9) << "SNR_out"
            << std::setw(9) << "dSNR"
            << std::setw(10) << "RMSE"
            << std::setw(9) << "Corr(r)"
            << std::setw(9) << "Conv(N)"
            << std::setw(10) << "Time(ms)"
            << std::setw(10) << "Mem(B)" << "\n"
            << std::string(102, '-') << "\n";
        log_print(hdr.str());
    }

    std::vector<double> exp3_algo_id, exp3_M, exp3_param, exp3_snr_in, exp3_snr_out,
        exp3_dsnr, exp3_rmse, exp3_corr, exp3_conv, exp3_ms, exp3_mem;

    for (std::size_t oi = 0; oi < orders.size(); ++oi) {
        const std::size_t M = orders[oi];

        // LMS with best mu for order M
        LMSConfig lcfg{M, 1, best_lms_mu_per_order[oi]};
        auto lres = run_lms_timed(lcfg, ch20_06.d_abd, {ch20_06.x_ref34}, 3);
        auto lm = Metrics::evaluate_simulation(ch20_06.d_abd, lres.error_e, ch20_06.f_true, eval_start, N);
        auto lconv = Metrics::estimate_convergence_samples(lres.error_e, ch20_06.f_true, 250, 0.25, 250);

        // RLS with best lambda for order M
        RLSConfig rcfg{M, 1, best_rls_lam_per_order[oi], kDefaultDelta};
        auto rres = run_rls_timed(rcfg, ch20_06.d_abd, {ch20_06.x_ref34}, 3);
        auto rm = Metrics::evaluate_simulation(ch20_06.d_abd, rres.error_e, ch20_06.f_true, eval_start, N);
        auto rconv = Metrics::estimate_convergence_samples(rres.error_e, ch20_06.f_true, 250, 0.25, 250);

        auto record_row = [&](int algo_id, const std::string& label, double param,
                              const SignalMetrics& m, std::size_t conv, const AdaptiveFilterResult& r) {
            exp3_algo_id.push_back(static_cast<double>(algo_id));
            exp3_M.push_back(static_cast<double>(M));
            exp3_param.push_back(param);
            exp3_snr_in.push_back(m.snr_in_db);
            exp3_snr_out.push_back(m.snr_out_db);
            exp3_dsnr.push_back(m.snr_improvement_db);
            exp3_rmse.push_back(m.rmse);
            exp3_corr.push_back(m.correlation);
            exp3_conv.push_back(static_cast<double>(conv));
            exp3_ms.push_back(r.elapsed_ms);
            exp3_mem.push_back(static_cast<double>(r.memory_bytes));

            std::ostringstream ss;
            ss << std::left << std::setw(12) << label
               << std::right << std::setw(5) << M
               << std::fixed << std::setw(10) << std::setprecision(5) << param
               << std::setw(9) << std::setprecision(2) << m.snr_in_db
               << std::setw(9) << std::setprecision(2) << m.snr_out_db
               << std::setw(9) << std::setprecision(2) << m.snr_improvement_db
               << std::setw(10) << std::setprecision(5) << m.rmse
               << std::setw(9) << std::setprecision(4) << m.correlation
               << std::setw(9) << conv
               << std::setw(10) << std::setprecision(3) << r.elapsed_ms
               << std::setw(10) << r.memory_bytes << "\n";
            log_print(ss.str());
        };

        record_row(0, "1-Ref LMS", lcfg.step_size, lm, lconv, lres);
        record_row(1, "1-Ref RLS", rcfg.forgetting_factor, rm, rconv, rres);
    }

    DataReader::save_csv(
        (csv_dir / "exp3_lms_vs_rls_orders.csv").string(),
        {"algo_id", "order_M", "param", "snr_in_db", "snr_out_db",
         "snr_imp_db", "rmse", "correlation", "conv_samples", "elapsed_ms", "memory_bytes"},
        {exp3_algo_id, exp3_M, exp3_param, exp3_snr_in, exp3_snr_out,
         exp3_dsnr, exp3_rmse, exp3_corr, exp3_conv, exp3_ms, exp3_mem}
    );

    // =========================================================================
    // Experiment 4: Single-Ref vs Dual-Ref ANC on Ch 20 & Ch 21 (M = 16)
    // =========================================================================
    log_print("\n--- [Experiment 4] Single-Ref (Ch34) vs Dual-Ref (Ch34+Ch33) ANC (M=16) ---\n");
    {
        std::ostringstream hdr;
        hdr << std::left << std::setw(8) << "Channel"
            << std::setw(12) << "Method"
            << std::right << std::setw(9) << "SNR_in"
            << std::setw(9) << "SNR_out"
            << std::setw(9) << "dSNR"
            << std::setw(10) << "RMSE"
            << std::setw(9) << "Corr(r)"
            << std::setw(9) << "Conv(N)"
            << std::setw(10) << "Time(ms)"
            << std::setw(10) << "Mem(B)" << "\n"
            << std::string(95, '-') << "\n";
        log_print(hdr.str());
    }

    constexpr std::size_t kStdOrder = 16;
    const double lms_alpha_opt = 0.005; // Stable low-misadjustment step ratio for ECG
    const double rls_lam_opt = 0.9999;  // High memory for stationary baseline ECG

    struct ChannelSpec {
        int ch_num;
        const LoadedChannelData* data;
    };
    const std::vector<ChannelSpec> ch_specs = {
        {20, &ch20_06},
        {21, &ch21_06}
    };

    std::vector<double> exp4_ch, exp4_method_id, exp4_nrefs, exp4_snr_in, exp4_snr_out,
        exp4_dsnr, exp4_rmse, exp4_corr, exp4_conv, exp4_ms, exp4_mem;

    // Store Ch 20 waveforms & convergence curves for plotting
    std::vector<double> ch20_e_lms1, ch20_e_lms2, ch20_e_rls1, ch20_e_rls2;

    for (const auto& spec : ch_specs) {
        const auto& cd = *spec.data;
        const double p1 = Preprocessor::signal_power(cd.x_ref34);
        const double p12 = p1 + Preprocessor::signal_power(cd.x_ref33);
        const double mu1 = lms_alpha_opt * (2.0 / (static_cast<double>(kStdOrder) * p1));
        const double mu2 = lms_alpha_opt * (2.0 / (static_cast<double>(kStdOrder) * p12));

        auto r_lms1 = run_lms_timed({kStdOrder, 1, mu1}, cd.d_abd, {cd.x_ref34}, 3);
        auto r_lms2 = run_lms_timed({kStdOrder, 2, mu2}, cd.d_abd, {cd.x_ref34, cd.x_ref33}, 3);
        auto r_rls1 = run_rls_timed({kStdOrder, 1, rls_lam_opt, kDefaultDelta}, cd.d_abd, {cd.x_ref34}, 3);
        auto r_rls2 = run_rls_timed({kStdOrder, 2, rls_lam_opt, kDefaultDelta}, cd.d_abd, {cd.x_ref34, cd.x_ref33}, 3);

        if (spec.ch_num == 20) {
            ch20_e_lms1 = r_lms1.error_e;
            ch20_e_lms2 = r_lms2.error_e;
            ch20_e_rls1 = r_rls1.error_e;
            ch20_e_rls2 = r_rls2.error_e;
        }

        const std::vector<std::pair<std::string, AdaptiveFilterResult>> runs = {
            {"1-Ref LMS", r_lms1},
            {"2-Ref LMS", r_lms2},
            {"1-Ref RLS", r_rls1},
            {"2-Ref RLS", r_rls2}
        };

        for (std::size_t mi = 0; mi < runs.size(); ++mi) {
            const auto& label = runs[mi].first;
            const auto& res = runs[mi].second;
            const int nrefs = (mi == 1 || mi == 3) ? 2 : 1;
            auto m = Metrics::evaluate_simulation(cd.d_abd, res.error_e, cd.f_true, eval_start, N);
            auto conv = Metrics::estimate_convergence_samples(res.error_e, cd.f_true, 250, 0.25, 250);

            exp4_ch.push_back(static_cast<double>(spec.ch_num));
            exp4_method_id.push_back(static_cast<double>(mi));
            exp4_nrefs.push_back(static_cast<double>(nrefs));
            exp4_snr_in.push_back(m.snr_in_db);
            exp4_snr_out.push_back(m.snr_out_db);
            exp4_dsnr.push_back(m.snr_improvement_db);
            exp4_rmse.push_back(m.rmse);
            exp4_corr.push_back(m.correlation);
            exp4_conv.push_back(static_cast<double>(conv));
            exp4_ms.push_back(res.elapsed_ms);
            exp4_mem.push_back(static_cast<double>(res.memory_bytes));

            std::ostringstream ss;
            ss << std::left << std::setw(8) << ("Ch" + std::to_string(spec.ch_num))
               << std::setw(12) << label
               << std::right << std::fixed
               << std::setw(9) << std::setprecision(2) << m.snr_in_db
               << std::setw(9) << std::setprecision(2) << m.snr_out_db
               << std::setw(9) << std::setprecision(2) << m.snr_improvement_db
               << std::setw(10) << std::setprecision(5) << m.rmse
               << std::setw(9) << std::setprecision(4) << m.correlation
               << std::setw(9) << conv
               << std::setw(10) << std::setprecision(3) << res.elapsed_ms
               << std::setw(10) << res.memory_bytes << "\n";
            log_print(ss.str());
        }
    }

    DataReader::save_csv(
        (csv_dir / "exp4_single_vs_dual_ref.csv").string(),
        {"channel", "method_id", "num_refs", "snr_in_db", "snr_out_db",
         "snr_imp_db", "rmse", "correlation", "conv_samples", "elapsed_ms", "memory_bytes"},
        {exp4_ch, exp4_method_id, exp4_nrefs, exp4_snr_in, exp4_snr_out,
         exp4_dsnr, exp4_rmse, exp4_corr, exp4_conv, exp4_ms, exp4_mem}
    );

    // Save Ch 20 extracted waveforms (all 4 methods) and head-to-head convergence curves
    DataReader::save_csv(
        (csv_dir / "exp3_waveforms_ch20.csv").string(),
        {"time_s", "d_abd", "f_true", "m_abd", "x_ref34", "x_ref33",
         "e_lms_1ref", "e_lms_2ref", "e_rls_1ref", "e_rls_2ref"},
        {ch20_06.time_s, ch20_06.d_abd, ch20_06.f_true, ch20_06.m_abd, ch20_06.x_ref34, ch20_06.x_ref33,
         ch20_e_lms1, ch20_e_lms2, ch20_e_rls1, ch20_e_rls2}
    );

    DataReader::save_csv(
        (csv_dir / "exp3_convergence_compare.csv").string(),
        {"time_s", "mse_lms_1ref", "mse_lms_2ref", "mse_rls_1ref", "mse_rls_2ref"},
        {
            subsample_vec(ch20_06.time_s, 10),
            subsample_vec(Metrics::moving_mse(ch20_e_lms1, ch20_06.f_true, 250), 10),
            subsample_vec(Metrics::moving_mse(ch20_e_lms2, ch20_06.f_true, 250), 10),
            subsample_vec(Metrics::moving_mse(ch20_e_rls1, ch20_06.f_true, 250), 10),
            subsample_vec(Metrics::moving_mse(ch20_e_rls2, ch20_06.f_true, 250), 10)
        }
    );

    // =========================================================================
    // Experiment 4B (P1): Noise Level Comparison (snr00dB, snr06dB, snr12dB)
    // =========================================================================
    log_print("\n--- [Experiment 4B - P1] Noise-Level Robustness (snr00dB / snr06dB / snr12dB, M=16) ---\n");
    {
        std::ostringstream hdr;
        hdr << std::left << std::setw(8) << "Noise"
            << std::setw(6) << "Ch"
            << std::setw(12) << "Method"
            << std::right << std::setw(9) << "SNR_in"
            << std::setw(9) << "SNR_out"
            << std::setw(9) << "dSNR"
            << std::setw(10) << "RMSE"
            << std::setw(9) << "Corr(r)" << "\n"
            << std::string(72, '-') << "\n";
        log_print(hdr.str());
    }

    struct NoiseSpec {
        int snr_db;
        std::string tag;
    };
    const std::vector<NoiseSpec> noise_specs = {
        {0, "snr00dB"},
        {6, "snr06dB"},
        {12, "snr12dB"}
    };

    std::vector<double> exp4b_noise_db, exp4b_ch, exp4b_method_id, exp4b_snr_in,
        exp4b_snr_out, exp4b_dsnr, exp4b_rmse, exp4b_corr;

    for (const auto& ns : noise_specs) {
        for (int ch_num : {20, 21}) {
            const std::string csv_file = (
                root / ("data/processed/sub01_" + ns.tag + "_l1_c0_ch" + std::to_string(ch_num) + "_60s.csv")
            ).string();
            if (!std::filesystem::exists(csv_file)) {
                log_print("  [WARN] Missing file: " + csv_file + "\n");
                continue;
            }
            const auto cd = load_fecgsyndb_csv(csv_file);
            const double p1 = Preprocessor::signal_power(cd.x_ref34);
            const double p12 = p1 + Preprocessor::signal_power(cd.x_ref33);
            const double mu1 = lms_alpha_opt * (2.0 / (static_cast<double>(kStdOrder) * p1));
            const double mu2 = lms_alpha_opt * (2.0 / (static_cast<double>(kStdOrder) * p12));

            const std::vector<std::pair<std::string, AdaptiveFilterResult>> runs = {
                {"1-Ref LMS", run_lms_timed({kStdOrder, 1, mu1}, cd.d_abd, {cd.x_ref34}, 1)},
                {"2-Ref LMS", run_lms_timed({kStdOrder, 2, mu2}, cd.d_abd, {cd.x_ref34, cd.x_ref33}, 1)},
                {"1-Ref RLS", run_rls_timed({kStdOrder, 1, rls_lam_opt, kDefaultDelta}, cd.d_abd, {cd.x_ref34}, 1)},
                {"2-Ref RLS", run_rls_timed({kStdOrder, 2, rls_lam_opt, kDefaultDelta}, cd.d_abd, {cd.x_ref34, cd.x_ref33}, 1)}
            };

            for (std::size_t mi = 0; mi < runs.size(); ++mi) {
                auto m = Metrics::evaluate_simulation(cd.d_abd, runs[mi].second.error_e, cd.f_true, eval_start, N);
                exp4b_noise_db.push_back(static_cast<double>(ns.snr_db));
                exp4b_ch.push_back(static_cast<double>(ch_num));
                exp4b_method_id.push_back(static_cast<double>(mi));
                exp4b_snr_in.push_back(m.snr_in_db);
                exp4b_snr_out.push_back(m.snr_out_db);
                exp4b_dsnr.push_back(m.snr_improvement_db);
                exp4b_rmse.push_back(m.rmse);
                exp4b_corr.push_back(m.correlation);

                std::ostringstream ss;
                ss << std::left << std::setw(8) << ns.tag
                   << std::setw(6) << ("Ch" + std::to_string(ch_num))
                   << std::setw(12) << runs[mi].first
                   << std::right << std::fixed
                   << std::setw(9) << std::setprecision(2) << m.snr_in_db
                   << std::setw(9) << std::setprecision(2) << m.snr_out_db
                   << std::setw(9) << std::setprecision(2) << m.snr_improvement_db
                   << std::setw(10) << std::setprecision(5) << m.rmse
                   << std::setw(9) << std::setprecision(4) << m.correlation << "\n";
                log_print(ss.str());
            }
        }
    }

    DataReader::save_csv(
        (csv_dir / "exp4b_noise_levels.csv").string(),
        {"noise_snr_db", "channel", "method_id", "snr_in_db", "snr_out_db",
         "snr_imp_db", "rmse", "correlation"},
        {exp4b_noise_db, exp4b_ch, exp4b_method_id, exp4b_snr_in,
         exp4b_snr_out, exp4b_dsnr, exp4b_rmse, exp4b_corr}
    );

    log_print("\n[DONE] All benchmark CSV results saved to results/csv/ and log to results/logs/benchmark_summary.txt\n");
    write_text_file(log_path.string(), log.str());
    return true;
}

bool ExperimentRunner::run_experiment5_qrs() const {
    const std::filesystem::path root(project_root_);
    const std::filesystem::path csv_dir = root / "results/csv";
    const std::filesystem::path log_path = root / "results/logs/exp5_qrs_summary.txt";
    std::filesystem::create_directories(csv_dir);

    std::ostringstream log;
    auto log_print = [&](const std::string& s) {
        std::cout << s;
        log << s;
    };

    log_print("\n===========================================================================\n");
    log_print(" [Experiment 5] Fetal QRS R-Peak Detection Benchmark (FECGSYNDB, M = 16)\n");
    log_print("===========================================================================\n");

    auto load_qrs_csv = [](const std::string& path) -> std::vector<std::size_t> {
        auto ds = DataReader::load_csv(path, 250.0);
        const auto& col = ds.get_column("sample_idx");
        std::vector<std::size_t> idx;
        idx.reserve(col.size());
        for (double v : col) {
            if (v >= 0.0) {
                idx.push_back(static_cast<std::size_t>(std::llround(v)));
            }
        }
        std::sort(idx.begin(), idx.end());
        return idx;
    };

    auto filter_range = [](const std::vector<std::size_t>& peaks,
                           std::size_t lo, std::size_t hi) -> std::vector<std::size_t> {
        std::vector<std::size_t> out;
        for (std::size_t p : peaks) {
            if (p >= lo && p < hi) {
                out.push_back(p);
            }
        }
        return out;
    };

    constexpr std::size_t kStdOrder = 16;
    constexpr double kLmsAlphaOpt = 0.005;
    constexpr double kRlsLamOpt = 0.9999;
    constexpr double kDefaultDelta = 0.01;
    constexpr double kFs = 250.0;
    constexpr std::size_t kEvalStart = 1250; // Exclude initial 5 s ANC convergence transient
    const std::size_t kTolSamples = static_cast<std::size_t>(std::floor(0.050 * kFs + 1e-9)); // 12 samples (48 ms <= 50 ms)

    QRSDetectorConfig qcfg;
    qcfg.sample_rate_hz = kFs;
    QRSDetector detector(qcfg);

    {
        std::ostringstream info;
        info << "Matching tolerance : +/-" << kTolSamples << " samples (+/-"
             << std::fixed << std::setprecision(1) << (kTolSamples * 1000.0 / kFs)
             << " ms, strict <= 50 ms)\n"
             << "Evaluation window  : 5.0 s .. 60.0 s (steady state, N_eval = 13,750)\n"
             << "Detector config    : BP " << qcfg.bandpass_low_hz << "-" << qcfg.bandpass_high_hz
             << " Hz (zero-phase Butterworth), MWI " << qcfg.mwi_window_ms
             << " ms, refractory " << qcfg.refractory_ms << " ms\n"
             << "FHR metric         : Median RR heart rate (bpm)\n\n"
             << std::left << std::setw(9) << "Noise"
             << std::setw(5) << "Ch"
             << std::setw(11) << "Method"
             << std::right << std::setw(5) << "TP"
             << std::setw(5) << "FP"
             << std::setw(5) << "FN"
             << std::setw(8) << "Se(%)"
             << std::setw(8) << "PPV(%)"
             << std::setw(8) << "F1(%)"
             << std::setw(8) << "MAE(ms)"
             << std::setw(8) << "FHR_r"
             << std::setw(8) << "FHR_d"
             << std::setw(8) << "|dFHR|"
             << std::setw(8) << "Det(ms)" << "\n"
             << std::string(104, '-') << "\n";
        log_print(info.str());
    }

    struct NoiseSpec {
        int snr_db;
        std::string tag;
    };
    const std::vector<NoiseSpec> noise_specs = {
        {0, "snr00dB"},
        {6, "snr06dB"},
        {12, "snr12dB"}
    };

    std::vector<double> col_noise, col_ch, col_mid, col_tp, col_fp, col_fn,
        col_se, col_ppv, col_f1, col_mae, col_fhr_r, col_fhr_d, col_fhr_err, col_det_ms;

    std::ostringstream peaks_csv;
    peaks_csv << "kind,method_id,sample_idx,time_s,is_tp\n";
    bool wrote_ref_ch20_06 = false;

    for (const auto& ns : noise_specs) {
        const std::string qrs_file = (
            root / ("data/processed/sub01_" + ns.tag + "_l1_c0_fqrs_60s.csv")
        ).string();
        if (!std::filesystem::exists(qrs_file)) {
            log_print("  [ERROR] Missing fetal QRS annotation file: " + qrs_file + "\n");
            return false;
        }
        const auto ref_all = load_qrs_csv(qrs_file);

        for (int ch_num : {20, 21}) {
            const std::string csv_file = (
                root / ("data/processed/sub01_" + ns.tag + "_l1_c0_ch" + std::to_string(ch_num) + "_60s.csv")
            ).string();
            if (!std::filesystem::exists(csv_file)) {
                log_print("  [WARN] Missing file: " + csv_file + "\n");
                continue;
            }
            const auto cd = load_fecgsyndb_csv(csv_file);
            const std::size_t n_total = cd.d_abd.size();
            const auto ref_eval = filter_range(ref_all, kEvalStart, n_total);
            const double fhr_ref = detector.estimate_median_heart_rate_bpm(ref_eval);

            const double p1 = Preprocessor::signal_power(cd.x_ref34);
            const double p12 = p1 + Preprocessor::signal_power(cd.x_ref33);
            const double mu1 = kLmsAlphaOpt * (2.0 / (static_cast<double>(kStdOrder) * p1));
            const double mu2 = kLmsAlphaOpt * (2.0 / (static_cast<double>(kStdOrder) * p12));

            const auto r_lms1 = run_lms_timed({kStdOrder, 1, mu1}, cd.d_abd, {cd.x_ref34}, 1);
            const auto r_lms2 = run_lms_timed({kStdOrder, 2, mu2}, cd.d_abd, {cd.x_ref34, cd.x_ref33}, 1);
            const auto r_rls1 = run_rls_timed({kStdOrder, 1, kRlsLamOpt, kDefaultDelta}, cd.d_abd, {cd.x_ref34}, 1);
            const auto r_rls2 = run_rls_timed({kStdOrder, 2, kRlsLamOpt, kDefaultDelta}, cd.d_abd, {cd.x_ref34, cd.x_ref33}, 1);

            struct MethodSig {
                std::string name;
                const std::vector<double>* sig;
            };
            const std::vector<MethodSig> methods = {
                {"Raw d(n)",  &cd.d_abd},
                {"1-Ref LMS", &r_lms1.error_e},
                {"2-Ref LMS", &r_lms2.error_e},
                {"1-Ref RLS", &r_rls1.error_e},
                {"2-Ref RLS", &r_rls2.error_e},
                {"f_true",    &cd.f_true}
            };

            const bool save_peaks = (ns.snr_db == 6 && ch_num == 20);
            if (save_peaks && !wrote_ref_ch20_06) {
                for (std::size_t rp : ref_eval) {
                    peaks_csv << "ref,-1," << rp << "," << std::fixed << std::setprecision(4)
                              << (static_cast<double>(rp) / kFs) << ",1\n";
                }
                wrote_ref_ch20_06 = true;
            }

            for (std::size_t mi = 0; mi < methods.size(); ++mi) {
                std::vector<std::size_t> det_all;
                std::vector<double> dtimes;
                for (int rep = 0; rep < 3; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    det_all = detector.detect_r_peaks(*methods[mi].sig);
                    const auto t1 = std::chrono::steady_clock::now();
                    dtimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                std::sort(dtimes.begin(), dtimes.end());
                const double det_ms = dtimes[1];

                const auto det_eval = filter_range(det_all, kEvalStart, n_total);
                std::vector<bool> det_is_tp;
                std::vector<bool> ref_is_tp;
                const auto rm = Metrics::evaluate_r_peaks(
                    det_eval, ref_eval, kTolSamples, kFs, &det_is_tp, &ref_is_tp
                );
                const double fhr_det = detector.estimate_median_heart_rate_bpm(det_eval);
                const double fhr_err = std::abs(fhr_det - fhr_ref);

                if (save_peaks) {
                    for (std::size_t k = 0; k < det_eval.size(); ++k) {
                        peaks_csv << "det," << mi << "," << det_eval[k] << ","
                                  << std::fixed << std::setprecision(4)
                                  << (static_cast<double>(det_eval[k]) / kFs) << ","
                                  << (det_is_tp[k] ? 1 : 0) << "\n";
                    }
                }

                col_noise.push_back(static_cast<double>(ns.snr_db));
                col_ch.push_back(static_cast<double>(ch_num));
                col_mid.push_back(static_cast<double>(mi));
                col_tp.push_back(static_cast<double>(rm.tp));
                col_fp.push_back(static_cast<double>(rm.fp));
                col_fn.push_back(static_cast<double>(rm.fn));
                col_se.push_back(rm.sensitivity * 100.0);
                col_ppv.push_back(rm.ppv * 100.0);
                col_f1.push_back(rm.f1 * 100.0);
                col_mae.push_back(rm.mae_ms);
                col_fhr_r.push_back(fhr_ref);
                col_fhr_d.push_back(fhr_det);
                col_fhr_err.push_back(fhr_err);
                col_det_ms.push_back(det_ms);

                std::ostringstream ss;
                ss << std::left << std::setw(9) << ns.tag
                   << std::setw(5) << ("Ch" + std::to_string(ch_num))
                   << std::setw(11) << methods[mi].name
                   << std::right << std::setw(5) << rm.tp
                   << std::setw(5) << rm.fp
                   << std::setw(5) << rm.fn
                   << std::fixed
                   << std::setw(8) << std::setprecision(2) << (rm.sensitivity * 100.0)
                   << std::setw(8) << std::setprecision(2) << (rm.ppv * 100.0)
                   << std::setw(8) << std::setprecision(2) << (rm.f1 * 100.0)
                   << std::setw(8) << std::setprecision(2) << rm.mae_ms
                   << std::setw(8) << std::setprecision(2) << fhr_ref
                   << std::setw(8) << std::setprecision(2) << fhr_det
                   << std::setw(8) << std::setprecision(2) << fhr_err
                   << std::setw(8) << std::setprecision(3) << det_ms << "\n";
                log_print(ss.str());
            }
            log_print("\n");
        }
    }

    DataReader::save_csv(
        (csv_dir / "exp5_qrs_detection.csv").string(),
        {"noise_snr_db", "channel", "method_id", "tp", "fp", "fn",
         "sensitivity_pct", "ppv_pct", "f1_pct", "mae_ms",
         "fhr_ref_bpm", "fhr_det_bpm", "fhr_err_bpm", "det_ms"},
        {col_noise, col_ch, col_mid, col_tp, col_fp, col_fn,
         col_se, col_ppv, col_f1, col_mae,
         col_fhr_r, col_fhr_d, col_fhr_err, col_det_ms}
    );
    write_text_file((csv_dir / "exp5_qrs_peaks_ch20.csv").string(), peaks_csv.str());
    write_text_file(log_path.string(), log.str());

    std::cout << "[DONE] Exp 5 saved to results/csv/exp5_qrs_detection.csv, "
              << "results/csv/exp5_qrs_peaks_ch20.csv, and results/logs/exp5_qrs_summary.txt\n";
    return true;
}

} // namespace fetal_ecg
