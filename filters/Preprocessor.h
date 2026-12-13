#pragma once

#include <cstddef>
#include <vector>

namespace fetal_ecg {

class Preprocessor {
public:
    // Subtract sample mean (DC removal) without distorting waveform morphology.
    static std::vector<double> remove_dc(const std::vector<double>& signal);

    // Compute average signal power E[x^2].
    static double signal_power(const std::vector<double>& signal);

    // Zero-mean and unit-variance normalization (optional for reference channels).
    static std::vector<double> standardize(const std::vector<double>& signal);

    // Delay a signal by `delay_samples` samples (zero-padded at start) to allow
    // causal FIR adaptive filters to model both causal and anti-causal coupling.
    static std::vector<double> apply_delay(const std::vector<double>& signal, std::size_t delay_samples);
};

} // namespace fetal_ecg
