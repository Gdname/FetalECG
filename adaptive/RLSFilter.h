#pragma once

#include "adaptive/LMSFilter.h"

#include <cstddef>
#include <vector>

namespace fetal_ecg {

struct RLSConfig {
    std::size_t filter_order = 16;   // M: taps per reference channel
    std::size_t num_refs = 1;        // K: number of reference channels
    double forgetting_factor = 0.999; // lambda in (0, 1]
    double delta = 0.01;             // P(0) = (1 / delta) * I
};

// Recursive Least Squares (RLS) adaptive noise canceller.
// Update equations:
//   p(n) = P(n-1) U(n)
//   k(n) = p(n) / (lambda + U^T(n) p(n))
//   y(n) = w^T(n-1) U(n)
//   e(n) = d(n) - y(n)
//   w(n) = w(n-1) + k(n) e(n)
//   P(n) = (1 / lambda) * [P(n-1) - k(n) U^T(n) P(n-1)]
class RLSFilter {
public:
    explicit RLSFilter(const RLSConfig& config);

    void reset();

    // Single-sample step for multi-reference input (x_refs.size() == num_refs).
    bool step(double d, const std::vector<double>& x_refs, double& y_out, double& e_out);

    // Single-sample step convenience overload for single-reference (num_refs == 1).
    bool step(double d, double x_ref, double& y_out, double& e_out);

    // Batch processing for single-reference ANC.
    AdaptiveFilterResult process(
        const std::vector<double>& d,
        const std::vector<double>& x_ref
    );

    // Batch processing for multi-reference ANC (x_refs.size() == num_refs).
    AdaptiveFilterResult process(
        const std::vector<double>& d,
        const std::vector<std::vector<double>>& x_refs
    );

    const RLSConfig& config() const { return cfg_; }
    const std::vector<double>& weights() const { return weights_; }
    std::size_t total_taps() const { return total_taps_; }
    std::size_t state_memory_bytes() const;

private:
    void push_reference_samples(const std::vector<double>& x_refs);

    RLSConfig cfg_;
    std::size_t total_taps_ = 0;
    std::vector<double> weights_; // Size L = K * M
    std::vector<double> u_vec_;   // Delay-line vector U(n), size L
    std::vector<double> p_mat_;   // Inverse correlation matrix P(n), row-major L x L
    std::vector<double> pu_vec_;  // Workspace p = P(n-1) * U(n), size L
    std::vector<double> k_vec_;   // Gain vector k(n), size L
};

} // namespace fetal_ecg
