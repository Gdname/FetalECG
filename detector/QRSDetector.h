#pragma once

#include <cstddef>
#include <vector>

namespace fetal_ecg {

// Configuration for the sampling-rate-agnostic fetal QRS detector
// (adapted from Pan-Tompkins with zero-phase bandpass filtering and
// robust dual-threshold tracking for faster, narrower fetal QRS complexes).
struct QRSDetectorConfig {
    double sample_rate_hz = 250.0;
    double bandpass_low_hz = 10.0;
    double bandpass_high_hz = 45.0;
    double mwi_window_ms = 60.0;       // Shorter than adult (150 ms) for narrow fetal QRS
    double refractory_ms = 220.0;      // Allows up to ~272 bpm while suppressing T-waves
    double search_window_ms = 40.0;    // Local |bandpass| peak-refinement half-width
    double init_window_sec = 2.0;      // Block duration for robust initial threshold estimation
    double threshold_coeff = 0.25;     // THR1 = NPKI + coeff * (SPKI - NPKI)
    double searchback_ratio = 0.50;    // THR2 = searchback_ratio * THR1
    double searchback_rr_factor = 1.66;// Trigger search-back when RR > factor * mean_rr
    bool use_searchback = true;
};

class QRSDetector {
public:
    explicit QRSDetector(double sample_rate_hz = 250.0);
    explicit QRSDetector(const QRSDetectorConfig& config);

    // Detect R-peak sample indices (0-based, sorted ascending) from an fECG signal.
    std::vector<std::size_t> detect_r_peaks(const std::vector<double>& fecg) const;

    // Estimate mean heart rate (bpm) from R-peak indices.
    double estimate_heart_rate_bpm(const std::vector<std::size_t>& r_peaks) const;

    // Estimate robust median heart rate (bpm) from RR intervals.
    double estimate_median_heart_rate_bpm(const std::vector<std::size_t>& r_peaks) const;

    const QRSDetectorConfig& config() const { return cfg_; }

private:
    QRSDetectorConfig cfg_;
};

} // namespace fetal_ecg
