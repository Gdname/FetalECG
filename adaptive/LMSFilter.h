#pragma once

#include <cstddef>
#include <vector>

namespace fetal_ecg {

struct AdaptiveFilterResult {
    std::vector<double> output_y;      // Estimated maternal interference y(n)
    std::vector<double> error_e;       // Extracted fECG + residual noise e(n) = d(n) - y(n)
    std::vector<double> final_weights; // Final FIR weights w(N)
    bool diverged = false;
    std::size_t diverge_index = 0;
    double elapsed_ms = 0.0;
    std::size_t memory_bytes = 0;      // State memory footprint (weights + delay line [+ P])
};

struct LMSConfig {
    std::size_t filter_order = 16;  // M: taps per reference channel
    std::size_t num_refs = 1;       // K: number of reference channels
    double step_size = 0.01;        // mu: LMS step size (no hidden factor of 2)
};

// Least Mean Squares (LMS) adaptive noise canceller.
// Update equations:
//   y(n)   = w^T(n) U(n)
//   e(n)   = d(n) - y(n)
//   w(n+1) = w(n) + mu * e(n) * U(n)
class LMSFilter {
public:
    explicit LMSFilter(const LMSConfig& config);

    void reset();

    // Single-sample step for multi-reference input (x_refs.size() == num_refs).
    // Returns false if numerical divergence is detected.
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

    const LMSConfig& config() const { return cfg_; }
    const std::vector<double>& weights() const { return weights_; }
    std::size_t total_taps() const { return total_taps_; }
    std::size_t state_memory_bytes() const;

private:
    void push_reference_samples(const std::vector<double>& x_refs);

    LMSConfig cfg_;
    std::size_t total_taps_ = 0;
    std::vector<double> weights_; // Size K * M
    std::vector<double> u_vec_;   // Concatenated delay-line vector U(n), size K * M
};

} // namespace fetal_ecg
