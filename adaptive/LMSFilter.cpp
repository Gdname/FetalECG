#include "adaptive/LMSFilter.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace fetal_ecg {

LMSFilter::LMSFilter(const LMSConfig& config) : cfg_(config) {
    if (cfg_.filter_order == 0) {
        throw std::invalid_argument("LMSFilter: filter_order must be >= 1.");
    }
    if (cfg_.num_refs == 0) {
        throw std::invalid_argument("LMSFilter: num_refs must be >= 1.");
    }
    if (!(cfg_.step_size > 0.0) || !std::isfinite(cfg_.step_size)) {
        throw std::invalid_argument("LMSFilter: step_size mu must be positive and finite.");
    }
    total_taps_ = cfg_.filter_order * cfg_.num_refs;
    weights_.assign(total_taps_, 0.0);
    u_vec_.assign(total_taps_, 0.0);
}

void LMSFilter::reset() {
    std::fill(weights_.begin(), weights_.end(), 0.0);
    std::fill(u_vec_.begin(), u_vec_.end(), 0.0);
}

std::size_t LMSFilter::state_memory_bytes() const {
    return (weights_.capacity() + u_vec_.capacity()) * sizeof(double);
}

void LMSFilter::push_reference_samples(const std::vector<double>& x_refs) {
    const std::size_t M = cfg_.filter_order;
    for (std::size_t k = 0; k < cfg_.num_refs; ++k) {
        const std::size_t offset = k * M;
        for (std::size_t m = M - 1; m > 0; --m) {
            u_vec_[offset + m] = u_vec_[offset + m - 1];
        }
        u_vec_[offset] = x_refs[k];
    }
}

bool LMSFilter::step(double d, const std::vector<double>& x_refs, double& y_out, double& e_out) {
    if (x_refs.size() != cfg_.num_refs) {
        throw std::invalid_argument("LMSFilter::step: x_refs size mismatch.");
    }

    push_reference_samples(x_refs);

    // y(n) = w^T(n) * U(n)
    double y = 0.0;
    for (std::size_t i = 0; i < total_taps_; ++i) {
        y += weights_[i] * u_vec_[i];
    }

    // e(n) = d(n) - y(n)
    const double e = d - y;
    if (!std::isfinite(y) || !std::isfinite(e) || std::fabs(e) > 1e9) {
        y_out = y;
        e_out = e;
        return false;
    }

    // w(n+1) = w(n) + mu * e(n) * U(n)
    const double step_e = cfg_.step_size * e;
    for (std::size_t i = 0; i < total_taps_; ++i) {
        weights_[i] += step_e * u_vec_[i];
        if (!std::isfinite(weights_[i])) {
            y_out = y;
            e_out = e;
            return false;
        }
    }

    y_out = y;
    e_out = e;
    return true;
}

bool LMSFilter::step(double d, double x_ref, double& y_out, double& e_out) {
    if (cfg_.num_refs != 1) {
        throw std::invalid_argument("LMSFilter::step(scalar): requires num_refs == 1.");
    }
    const std::vector<double> single{x_ref};
    return step(d, single, y_out, e_out);
}

AdaptiveFilterResult LMSFilter::process(
    const std::vector<double>& d,
    const std::vector<double>& x_ref
) {
    return process(d, std::vector<std::vector<double>>{x_ref});
}

AdaptiveFilterResult LMSFilter::process(
    const std::vector<double>& d,
    const std::vector<std::vector<double>>& x_refs
) {
    if (x_refs.size() != cfg_.num_refs) {
        throw std::invalid_argument("LMSFilter::process: reference channel count mismatch.");
    }
    const std::size_t N = d.size();
    for (const auto& ch : x_refs) {
        if (ch.size() != N) {
            throw std::invalid_argument("LMSFilter::process: reference length must match d.");
        }
    }

    reset();

    AdaptiveFilterResult res;
    res.output_y.assign(N, 0.0);
    res.error_e.assign(N, 0.0);
    res.memory_bytes = state_memory_bytes();

    std::vector<double> x_sample(cfg_.num_refs, 0.0);

    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t n = 0; n < N; ++n) {
        for (std::size_t k = 0; k < cfg_.num_refs; ++k) {
            x_sample[k] = x_refs[k][n];
        }
        double y = 0.0;
        double e = 0.0;
        if (!step(d[n], x_sample, y, e)) {
            res.diverged = true;
            res.diverge_index = n;
            break;
        }
        res.output_y[n] = y;
        res.error_e[n] = e;
    }
    const auto t1 = std::chrono::steady_clock::now();

    res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.final_weights = weights_;
    return res;
}

} // namespace fetal_ecg
