#include "filters/Preprocessor.h"

#include <cmath>
#include <numeric>

namespace fetal_ecg {

std::vector<double> Preprocessor::remove_dc(const std::vector<double>& signal) {
    if (signal.empty()) {
        return {};
    }
    const double sum = std::accumulate(signal.begin(), signal.end(), 0.0);
    const double mean = sum / static_cast<double>(signal.size());
    std::vector<double> out(signal.size());
    for (std::size_t i = 0; i < signal.size(); ++i) {
        out[i] = signal[i] - mean;
    }
    return out;
}

double Preprocessor::signal_power(const std::vector<double>& signal) {
    if (signal.empty()) {
        return 0.0;
    }
    double sum_sq = 0.0;
    for (double v : signal) {
        sum_sq += v * v;
    }
    return sum_sq / static_cast<double>(signal.size());
}

std::vector<double> Preprocessor::standardize(const std::vector<double>& signal) {
    auto centered = remove_dc(signal);
    const double power = signal_power(centered);
    const double std_dev = std::sqrt(power);
    if (std_dev <= 1e-15) {
        return centered;
    }
    for (double& v : centered) {
        v /= std_dev;
    }
    return centered;
}

std::vector<double> Preprocessor::apply_delay(const std::vector<double>& signal, std::size_t delay_samples) {
    if (delay_samples == 0 || signal.empty()) {
        return signal;
    }
    std::vector<double> out(signal.size(), 0.0);
    for (std::size_t i = delay_samples; i < signal.size(); ++i) {
        out[i] = signal[i - delay_samples];
    }
    return out;
}

} // namespace fetal_ecg
