#pragma once

#include <cstddef>
#include <vector>

namespace fetal_ecg {

struct SignalMetrics {
    double snr_in_db = 0.0;
    double snr_out_db = 0.0;
    double snr_improvement_db = 0.0;
    double rmse = 0.0;
    double correlation = 0.0;
    std::size_t eval_start = 0;
    std::size_t eval_end = 0;
};

struct RPeakMetrics {
    std::size_t tp = 0;
    std::size_t fp = 0;
    std::size_t fn = 0;
    double sensitivity = 0.0;
    double ppv = 0.0;
    double f1 = 0.0;
    double mae_ms = 0.0; // Mean absolute timing error of matched TP peaks (ms)
};

class Metrics {
public:
    // Compute simulation metrics over [start_idx, end_idx), excluding initial convergence transient.
    // If end_idx == 0 or > N, uses N.
    static SignalMetrics evaluate_simulation(
        const std::vector<double>& d_mixed,
        const std::vector<double>& e_extracted,
        const std::vector<double>& f_true,
        std::size_t start_idx = 0,
        std::size_t end_idx = 0
    );

    // Moving-window MSE of (e - f) for convergence curve analysis.
    static std::vector<double> moving_mse(
        const std::vector<double>& e_extracted,
        const std::vector<double>& f_true,
        std::size_t window_len
    );

    // Estimate convergence sample index: first sample where moving MSE drops within
    // (1 + margin_ratio) of the steady-state MSE (computed on the final 25% of the signal)
    // and stays below that threshold for `hold_samples` consecutive samples.
    static std::size_t estimate_convergence_samples(
        const std::vector<double>& e_extracted,
        const std::vector<double>& f_true,
        std::size_t window_len = 250,
        double margin_ratio = 0.25,
        std::size_t hold_samples = 250
    );

    // Compute Sensitivity, PPV, F1, and TP localization MAE (ms) for R-peak detection.
    // Uses greedy nearest-pair one-to-one matching within tolerance_samples.
    // Optional output flags record per-peak TP status for detected/reference arrays.
    static RPeakMetrics evaluate_r_peaks(
        const std::vector<std::size_t>& detected,
        const std::vector<std::size_t>& reference,
        std::size_t tolerance_samples,
        double sample_rate_hz = 250.0,
        std::vector<bool>* det_is_tp = nullptr,
        std::vector<bool>* ref_is_tp = nullptr
    );
};

} // namespace fetal_ecg
