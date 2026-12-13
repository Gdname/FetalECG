#include "metrics/Metrics.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace fetal_ecg {

SignalMetrics Metrics::evaluate_simulation(
    const std::vector<double>& d_mixed,
    const std::vector<double>& e_extracted,
    const std::vector<double>& f_true,
    std::size_t start_idx,
    std::size_t end_idx
) {
    const std::size_t N = f_true.size();
    if (d_mixed.size() != N || e_extracted.size() != N || N == 0) {
        throw std::invalid_argument("Metrics::evaluate_simulation: signal lengths must match and be non-empty.");
    }
    if (end_idx == 0 || end_idx > N) {
        end_idx = N;
    }
    if (start_idx >= end_idx) {
        throw std::invalid_argument("Metrics::evaluate_simulation: invalid evaluation range.");
    }

    const std::size_t count = end_idx - start_idx;
    const double n_dbl = static_cast<double>(count);

    double sum_f2 = 0.0;
    double sum_in_err2 = 0.0;
    double sum_out_err2 = 0.0;

    double mean_e = 0.0;
    double mean_f = 0.0;
    for (std::size_t i = start_idx; i < end_idx; ++i) {
        const double f = f_true[i];
        const double d = d_mixed[i];
        const double e = e_extracted[i];

        sum_f2 += f * f;
        const double err_in = d - f;
        const double err_out = e - f;
        sum_in_err2 += err_in * err_in;
        sum_out_err2 += err_out * err_out;

        mean_e += e;
        mean_f += f;
    }
    mean_e /= n_dbl;
    mean_f /= n_dbl;

    double cov_ef = 0.0;
    double var_e = 0.0;
    double var_f = 0.0;
    for (std::size_t i = start_idx; i < end_idx; ++i) {
        const double de = e_extracted[i] - mean_e;
        const double df = f_true[i] - mean_f;
        cov_ef += de * df;
        var_e += de * de;
        var_f += df * df;
    }

    constexpr double kEps = 1e-18;
    SignalMetrics m;
    m.eval_start = start_idx;
    m.eval_end = end_idx;
    m.snr_in_db = 10.0 * std::log10((sum_f2 + kEps) / (sum_in_err2 + kEps));
    m.snr_out_db = 10.0 * std::log10((sum_f2 + kEps) / (sum_out_err2 + kEps));
    m.snr_improvement_db = m.snr_out_db - m.snr_in_db;
    m.rmse = std::sqrt(sum_out_err2 / n_dbl);
    const double denom = std::sqrt(var_e * var_f);
    m.correlation = (denom > kEps) ? (cov_ef / denom) : 0.0;
    return m;
}

std::vector<double> Metrics::moving_mse(
    const std::vector<double>& e_extracted,
    const std::vector<double>& f_true,
    std::size_t window_len
) {
    const std::size_t N = f_true.size();
    if (e_extracted.size() != N || N == 0 || window_len == 0) {
        return {};
    }

    std::vector<double> curve(N, 0.0);
    double running_sum = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
        const double diff = e_extracted[i] - f_true[i];
        running_sum += diff * diff;
        if (i >= window_len) {
            const double old_diff = e_extracted[i - window_len] - f_true[i - window_len];
            running_sum -= old_diff * old_diff;
        }
        const std::size_t denom = std::min(i + 1, window_len);
        curve[i] = running_sum / static_cast<double>(denom);
    }
    return curve;
}

std::size_t Metrics::estimate_convergence_samples(
    const std::vector<double>& e_extracted,
    const std::vector<double>& f_true,
    std::size_t window_len,
    double margin_ratio,
    std::size_t hold_samples
) {
    auto mse_curve = moving_mse(e_extracted, f_true, window_len);
    const std::size_t N = mse_curve.size();
    if (N == 0) {
        return 0;
    }

    const std::size_t ss_start = (N * 3) / 4;
    double ss_mse = 0.0;
    for (std::size_t i = ss_start; i < N; ++i) {
        ss_mse += mse_curve[i];
    }
    ss_mse /= static_cast<double>(N - ss_start);
    const double threshold = ss_mse * (1.0 + margin_ratio);

    std::size_t streak = 0;
    for (std::size_t i = window_len; i < N; ++i) {
        if (mse_curve[i] <= threshold) {
            ++streak;
            if (streak >= hold_samples) {
                return (i + 1 >= hold_samples) ? (i + 1 - hold_samples) : 0;
            }
        } else {
            streak = 0;
        }
    }
    return N;
}

RPeakMetrics Metrics::evaluate_r_peaks(
    const std::vector<std::size_t>& detected,
    const std::vector<std::size_t>& reference,
    std::size_t tolerance_samples
) {
    std::vector<bool> ref_matched(reference.size(), false);
    RPeakMetrics m;

    for (std::size_t det : detected) {
        std::size_t best_j = reference.size();
        std::size_t best_dist = tolerance_samples + 1;
        for (std::size_t j = 0; j < reference.size(); ++j) {
            if (ref_matched[j]) continue;
            const std::size_t dist = (det >= reference[j]) ? (det - reference[j]) : (reference[j] - det);
            if (dist <= tolerance_samples && dist < best_dist) {
                best_dist = dist;
                best_j = j;
            }
        }
        if (best_j < reference.size()) {
            ref_matched[best_j] = true;
            ++m.tp;
        } else {
            ++m.fp;
        }
    }

    for (bool matched : ref_matched) {
        if (!matched) ++m.fn;
    }

    if (m.tp + m.fn > 0) {
        m.sensitivity = static_cast<double>(m.tp) / static_cast<double>(m.tp + m.fn);
    }
    if (m.tp + m.fp > 0) {
        m.ppv = static_cast<double>(m.tp) / static_cast<double>(m.tp + m.fp);
    }
    if (m.sensitivity + m.ppv > 0.0) {
        m.f1 = 2.0 * m.sensitivity * m.ppv / (m.sensitivity + m.ppv);
    }
    return m;
}

} // namespace fetal_ecg
