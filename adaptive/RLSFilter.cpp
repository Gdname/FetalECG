#include "adaptive/RLSFilter.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace fetal_ecg {

RLSFilter::RLSFilter(const RLSConfig& config) : cfg_(config) {
    if (cfg_.filter_order == 0) {
        throw std::invalid_argument("RLSFilter: filter_order must be >= 1.");
    }
    if (cfg_.num_refs == 0) {
        throw std::invalid_argument("RLSFilter: num_refs must be >= 1.");
    }
    if (!(cfg_.forgetting_factor > 0.0 && cfg_.forgetting_factor <= 1.0) ||
        !std::isfinite(cfg_.forgetting_factor)) {
        throw std::invalid_argument("RLSFilter: forgetting_factor lambda must be in (0, 1].");
    }
    if (!(cfg_.delta > 0.0) || !std::isfinite(cfg_.delta)) {
        throw std::invalid_argument("RLSFilter: delta must be positive and finite.");
    }

    total_taps_ = cfg_.filter_order * cfg_.num_refs;
    weights_.assign(total_taps_, 0.0);
    u_vec_.assign(total_taps_, 0.0);
    p_mat_.assign(total_taps_ * total_taps_, 0.0);
    pu_vec_.assign(total_taps_, 0.0);
    k_vec_.assign(total_taps_, 0.0);
    reset();
}

void RLSFilter::reset() {
    std::fill(weights_.begin(), weights_.end(), 0.0);
    std::fill(u_vec_.begin(), u_vec_.end(), 0.0);
    std::fill(p_mat_.begin(), p_mat_.end(), 0.0);
    std::fill(pu_vec_.begin(), pu_vec_.end(), 0.0);
    std::fill(k_vec_.begin(), k_vec_.end(), 0.0);

    const double inv_delta = 1.0 / cfg_.delta;
    for (std::size_t i = 0; i < total_taps_; ++i) {
        p_mat_[i * total_taps_ + i] = inv_delta;
    }
}

std::size_t RLSFilter::state_memory_bytes() const {
    return (weights_.capacity() + u_vec_.capacity() + p_mat_.capacity() +
            pu_vec_.capacity() + k_vec_.capacity()) *
           sizeof(double);
}

void RLSFilter::push_reference_samples(const std::vector<double>& x_refs) {
    const std::size_t M = cfg_.filter_order;
    for (std::size_t k = 0; k < cfg_.num_refs; ++k) {
        const std::size_t offset = k * M;
        for (std::size_t m = M - 1; m > 0; --m) {
            u_vec_[offset + m] = u_vec_[offset + m - 1];
        }
        u_vec_[offset] = x_refs[k];
    }
}

bool RLSFilter::step(double d, const std::vector<double>& x_refs, double& y_out, double& e_out) {
    if (x_refs.size() != cfg_.num_refs) {
        throw std::invalid_argument("RLSFilter::step: x_refs size mismatch.");
    }

    push_reference_samples(x_refs);

    const std::size_t L = total_taps_;
    const double lambda = cfg_.forgetting_factor;
    const double inv_lambda = 1.0 / lambda;

    // 1. pu = P(n-1) * U(n)
    for (std::size_t i = 0; i < L; ++i) {
        const double* row = &p_mat_[i * L];
        double sum = 0.0;
        for (std::size_t j = 0; j < L; ++j) {
            sum += row[j] * u_vec_[j];
        }
        pu_vec_[i] = sum;
    }

    // 2. denom = lambda + U^T(n) * P(n-1) * U(n)
    double u_p_u = 0.0;
    for (std::size_t i = 0; i < L; ++i) {
        u_p_u += u_vec_[i] * pu_vec_[i];
    }
    const double denom = lambda + u_p_u;
    if (!std::isfinite(denom) || denom <= 1e-18) {
        y_out = 0.0;
        e_out = d;
        return false;
    }

    // 3. Gain vector k(n) = pu / denom
    const double inv_denom = 1.0 / denom;
    for (std::size_t i = 0; i < L; ++i) {
        k_vec_[i] = pu_vec_[i] * inv_denom;
    }

    // 4. A priori output y(n) = w^T(n-1) * U(n), error e(n) = d(n) - y(n)
    double y = 0.0;
    for (std::size_t i = 0; i < L; ++i) {
        y += weights_[i] * u_vec_[i];
    }
    const double e = d - y;
    if (!std::isfinite(y) || !std::isfinite(e) || std::fabs(e) > 1e9) {
        y_out = y;
        e_out = e;
        return false;
    }

    // 5. Weight update: w(n) = w(n-1) + k(n) * e(n)
    for (std::size_t i = 0; i < L; ++i) {
        weights_[i] += k_vec_[i] * e;
        if (!std::isfinite(weights_[i])) {
            y_out = y;
            e_out = e;
            return false;
        }
    }

    // 6. Covariance matrix update:
    //    P(n) = (1 / lambda) * [P(n-1) - k(n) * U^T(n) * P(n-1)]
    //    Since P(n-1) is symmetric, U^T(n) * P(n-1) == pu^T.
    //    We compute upper triangle and mirror to lower triangle to enforce exact symmetry
    //    against floating-point roundoff over long ECG records.
    for (std::size_t i = 0; i < L; ++i) {
        const double ki = k_vec_[i];
        double* row_i = &p_mat_[i * L];
        for (std::size_t j = i; j < L; ++j) {
            const double val = (row_i[j] - ki * pu_vec_[j]) * inv_lambda;
            row_i[j] = val;
            p_mat_[j * L + i] = val;
        }
        if (!std::isfinite(row_i[i])) {
            y_out = y;
            e_out = e;
            return false;
        }
    }

    y_out = y;
    e_out = e;
    return true;
}

bool RLSFilter::step(double d, double x_ref, double& y_out, double& e_out) {
    if (cfg_.num_refs != 1) {
        throw std::invalid_argument("RLSFilter::step(scalar): requires num_refs == 1.");
    }
    const std::vector<double> single{x_ref};
    return step(d, single, y_out, e_out);
}

AdaptiveFilterResult RLSFilter::process(
    const std::vector<double>& d,
    const std::vector<double>& x_ref
) {
    return process(d, std::vector<std::vector<double>>{x_ref});
}

AdaptiveFilterResult RLSFilter::process(
    const std::vector<double>& d,
    const std::vector<std::vector<double>>& x_refs
) {
    if (x_refs.size() != cfg_.num_refs) {
        throw std::invalid_argument("RLSFilter::process: reference channel count mismatch.");
    }
    const std::size_t N = d.size();
    for (const auto& ch : x_refs) {
        if (ch.size() != N) {
            throw std::invalid_argument("RLSFilter::process: reference length must match d.");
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
