#pragma once

#include <cstddef>
#include <vector>

namespace fetal_ecg {

// Reserved for Phase 2 (Final Report): Fetal QRS complex / R-peak detector
// for benchmarking on the 2020 real maternal-fetal ECG dataset.
class QRSDetector {
public:
    explicit QRSDetector(double sample_rate_hz = 250.0);

    // Detect R-peak sample indices from extracted fECG signal.
    std::vector<std::size_t> detect_r_peaks(const std::vector<double>& fecg) const;

    // Estimate mean heart rate (bpm) from R-peak indices.
    double estimate_heart_rate_bpm(const std::vector<std::size_t>& r_peaks) const;

private:
    double fs_;
};

} // namespace fetal_ecg
