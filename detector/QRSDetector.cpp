#include "detector/QRSDetector.h"

namespace fetal_ecg {

QRSDetector::QRSDetector(double sample_rate_hz) : fs_(sample_rate_hz) {}

std::vector<std::size_t> QRSDetector::detect_r_peaks(const std::vector<double>& /*fecg*/) const {
    // Intentionally deferred to Phase 2 (Final Report) per project plan section 5.3.
    return {};
}

double QRSDetector::estimate_heart_rate_bpm(const std::vector<std::size_t>& r_peaks) const {
    if (r_peaks.size() < 2 || fs_ <= 0.0) {
        return 0.0;
    }
    double total_rr_samples = static_cast<double>(r_peaks.back() - r_peaks.front());
    double mean_rr_sec = (total_rr_samples / static_cast<double>(r_peaks.size() - 1)) / fs_;
    return (mean_rr_sec > 0.0) ? (60.0 / mean_rr_sec) : 0.0;
}

} // namespace fetal_ecg
