#include "detector/QRSDetector.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace fetal_ecg {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct BiquadCoeffs {
    double b0 = 1.0;
    double b1 = 0.0;
    double b2 = 0.0;
    double a1 = 0.0;
    double a2 = 0.0;
};

BiquadCoeffs make_butterworth_lowpass(double cutoff_hz, double fs) {
    const double k = std::tan(kPi * cutoff_hz / fs);
    const double k2 = k * k;
    const double sqrt2 = std::sqrt(2.0);
    const double norm = 1.0 / (1.0 + sqrt2 * k + k2);
    BiquadCoeffs c;
    c.b0 = k2 * norm;
    c.b1 = 2.0 * c.b0;
    c.b2 = c.b0;
    c.a1 = 2.0 * (k2 - 1.0) * norm;
    c.a2 = (1.0 - sqrt2 * k + k2) * norm;
    return c;
}

BiquadCoeffs make_butterworth_highpass(double cutoff_hz, double fs) {
    const double k = std::tan(kPi * cutoff_hz / fs);
    const double k2 = k * k;
    const double sqrt2 = std::sqrt(2.0);
    const double norm = 1.0 / (1.0 + sqrt2 * k + k2);
    BiquadCoeffs c;
    c.b0 = 1.0 * norm;
    c.b1 = -2.0 * norm;
    c.b2 = c.b0;
    c.a1 = 2.0 * (k2 - 1.0) * norm;
    c.a2 = (1.0 - sqrt2 * k + k2) * norm;
    return c;
}

void apply_biquad_inplace(std::vector<double>& x, const BiquadCoeffs& c) {
    double z1 = 0.0;
    double z2 = 0.0;
    for (double& sample : x) {
        const double in = sample;
        const double out = c.b0 * in + z1;
        z1 = c.b1 * in - c.a1 * out + z2;
        z2 = c.b2 * in - c.a2 * out;
        sample = out;
    }
}

// Zero-phase forward-backward biquad filter with odd-symmetric reflection padding.
std::vector<double> filtfilt_biquad(
    const std::vector<double>& x,
    const BiquadCoeffs& c,
    std::size_t pad_len
) {
    const std::size_t n = x.size();
    if (n < 4) {
        return x;
    }
    const std::size_t pad = std::min(pad_len, n - 1);
    std::vector<double> buf(n + 2 * pad, 0.0);

    for (std::size_t i = 0; i < pad; ++i) {
        buf[pad - 1 - i] = 2.0 * x[0] - x[i + 1];
    }
    std::copy(x.begin(), x.end(), buf.begin() + static_cast<std::ptrdiff_t>(pad));
    for (std::size_t i = 0; i < pad; ++i) {
        buf[pad + n + i] = 2.0 * x[n - 1] - x[n - 2 - i];
    }

    apply_biquad_inplace(buf, c);
    std::reverse(buf.begin(), buf.end());
    apply_biquad_inplace(buf, c);
    std::reverse(buf.begin(), buf.end());

    return std::vector<double>(
        buf.begin() + static_cast<std::ptrdiff_t>(pad),
        buf.begin() + static_cast<std::ptrdiff_t>(pad + n)
    );
}

double compute_percentile(std::vector<double> vals, double q) {
    if (vals.empty()) {
        return 0.0;
    }
    std::sort(vals.begin(), vals.end());
    const double pos = std::clamp(q, 0.0, 1.0) * static_cast<double>(vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1, vals.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

double mean_of_deque(const std::vector<double>& rr_buf, double fallback) {
    if (rr_buf.empty()) {
        return fallback;
    }
    const double sum = std::accumulate(rr_buf.begin(), rr_buf.end(), 0.0);
    return sum / static_cast<double>(rr_buf.size());
}

void push_rr(std::vector<double>& rr_buf, double rr, std::size_t max_len) {
    rr_buf.push_back(rr);
    if (rr_buf.size() > max_len) {
        rr_buf.erase(rr_buf.begin());
    }
}

} // namespace

QRSDetector::QRSDetector(double sample_rate_hz) {
    cfg_.sample_rate_hz = sample_rate_hz;
}

QRSDetector::QRSDetector(const QRSDetectorConfig& config) : cfg_(config) {}

std::vector<std::size_t> QRSDetector::detect_r_peaks(const std::vector<double>& fecg) const {
    const std::size_t n = fecg.size();
    const double fs = cfg_.sample_rate_hz;
    if (n < 16 || fs <= 20.0) {
        return {};
    }

    // 1. Remove DC offset and sanitize any non-finite values.
    std::vector<double> clean(n, 0.0);
    double sum = 0.0;
    std::size_t valid_count = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isfinite(fecg[i])) {
            clean[i] = fecg[i];
            sum += fecg[i];
            ++valid_count;
        }
    }
    if (valid_count < 16) {
        return {};
    }
    const double mean = sum / static_cast<double>(valid_count);
    for (double& v : clean) {
        v -= mean;
    }

    // Check for near-zero signal.
    double energy = 0.0;
    for (double v : clean) {
        energy += v * v;
    }
    if (energy <= 1e-24) {
        return {};
    }

    // 2. Zero-phase 2nd-order Butterworth bandpass filter (HPF + LPF).
    const double f_low = std::clamp(cfg_.bandpass_low_hz, 0.5, 0.38 * fs);
    const double f_high = std::clamp(cfg_.bandpass_high_hz, f_low + 2.0, 0.45 * fs);
    const std::size_t pad_len = std::max<std::size_t>(
        32, static_cast<std::size_t>(std::llround(0.5 * fs))
    );
    const BiquadCoeffs hpf = make_butterworth_highpass(f_low, fs);
    const BiquadCoeffs lpf = make_butterworth_lowpass(f_high, fs);
    std::vector<double> bp = filtfilt_biquad(clean, hpf, pad_len);
    bp = filtfilt_biquad(bp, lpf, pad_len);

    // 3. Sampling-rate-adaptive 5-point derivative (covers ~+/-8 ms).
    const std::size_t step = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(fs / 250.0))
    );
    const std::size_t margin = 2 * step;
    const double inv_scale = 1.0 / (8.0 * static_cast<double>(step));
    std::vector<double> sq(n, 0.0);
    for (std::size_t i = margin; i + margin < n; ++i) {
        const double d = (-bp[i - 2 * step] - 2.0 * bp[i - step] +
                          2.0 * bp[i + step] + bp[i + 2 * step]) * inv_scale;
        // 4. Squaring
        sq[i] = d * d;
    }

    // 5. Centered (zero-phase) moving-window integration (MWI).
    std::size_t mwi_win = std::max<std::size_t>(
        3, static_cast<std::size_t>(std::llround(cfg_.mwi_window_ms * fs / 1000.0))
    );
    if ((mwi_win % 2) == 0) {
        ++mwi_win;
    }
    const std::size_t half_win = mwi_win / 2;
    std::vector<double> prefix(n + 1, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        prefix[i + 1] = prefix[i] + sq[i];
    }
    std::vector<double> mwi(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t lo = (i > half_win) ? (i - half_win) : 0;
        const std::size_t hi = std::min(n - 1, i + half_win);
        mwi[i] = (prefix[hi + 1] - prefix[lo]) / static_cast<double>(hi - lo + 1);
    }

    // 6. Extract candidate local maxima from MWI (handling flat plateaus).
    struct Candidate {
        std::size_t idx;
        double val;
    };
    std::vector<Candidate> cands;
    cands.reserve(n / 10);
    for (std::size_t i = 1; i + 1 < n; ) {
        if (mwi[i] > mwi[i - 1]) {
            std::size_t j = i;
            while (j + 1 < n && mwi[j + 1] == mwi[i]) {
                ++j;
            }
            if (j + 1 < n && mwi[j] > mwi[j + 1] && mwi[i] > 0.0) {
                cands.push_back({(i + j) / 2, mwi[i]});
            }
            i = j + 1;
        } else {
            ++i;
        }
    }
    if (cands.empty()) {
        return {};
    }

    // 7. Robust initial SPKI / NPKI using median of per-block MWI maxima
    //    (immune to initial ANC convergence transients or isolated artifacts).
    const std::size_t block_len = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(cfg_.init_window_sec * fs))
    );
    std::vector<double> block_max;
    std::vector<double> block_med;
    for (std::size_t start = 0; start < n; start += block_len) {
        const std::size_t end = std::min(n, start + block_len);
        if (end - start < block_len / 2 && !block_max.empty()) {
            continue;
        }
        double bmax = 0.0;
        std::vector<double> bvals;
        bvals.reserve((end - start) / 4 + 1);
        for (std::size_t k = start; k < end; k += 4) {
            bvals.push_back(mwi[k]);
        }
        for (std::size_t k = start; k < end; ++k) {
            if (mwi[k] > bmax) {
                bmax = mwi[k];
            }
        }
        if (bmax > 0.0) {
            block_max.push_back(bmax);
            block_med.push_back(compute_percentile(bvals, 0.50));
        }
    }
    if (block_max.empty()) {
        return {};
    }

    double spki = compute_percentile(block_max, 0.50);
    double npki = compute_percentile(block_med, 0.50);
    if (spki <= npki) {
        npki = 0.1 * spki;
    }
    const double coeff = std::clamp(cfg_.threshold_coeff, 0.05, 0.75);
    double thr1 = npki + coeff * (spki - npki);
    double thr2 = cfg_.searchback_ratio * thr1;

    // 8. Adaptive dual-threshold Pan-Tompkins detection with search-back.
    const std::size_t refractory = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(cfg_.refractory_ms * fs / 1000.0))
    );
    const double min_rr_valid = std::max(static_cast<double>(refractory), 0.25 * fs); // <= 240 bpm
    const double max_rr_valid = 0.75 * fs;                                            // >= 80 bpm
    const double default_rr = 0.42 * fs;                                              // ~143 bpm

    std::vector<double> rr_recent;
    rr_recent.reserve(8);
    std::vector<std::size_t> qrs_mwi;
    std::vector<double> qrs_mwi_val;
    qrs_mwi.reserve(n / refractory + 1);
    qrs_mwi_val.reserve(n / refractory + 1);

    auto update_thresholds = [&]() {
        if (spki <= npki) {
            spki = npki * 2.0 + 1e-18;
        }
        thr1 = npki + coeff * (spki - npki);
        thr2 = cfg_.searchback_ratio * thr1;
    };

    for (std::size_t ci = 0; ci < cands.size(); ++ci) {
        const std::size_t idx = cands[ci].idx;
        const double val = cands[ci].val;

        if (!qrs_mwi.empty()) {
            const std::size_t last_idx = qrs_mwi.back();
            const std::size_t gap = idx - last_idx;

            // Within refractory period: replace if the new peak is clearly stronger.
            if (gap < refractory) {
                if (val > qrs_mwi_val.back()) {
                    qrs_mwi.back() = idx;
                    qrs_mwi_val.back() = val;
                    spki = 0.125 * val + 0.875 * spki;
                    update_thresholds();
                }
                continue;
            }

            // Search-back if gap exceeds searchback_rr_factor * mean_rr.
            const double rr_avg = mean_of_deque(rr_recent, default_rr);
            if (cfg_.use_searchback &&
                static_cast<double>(gap) > cfg_.searchback_rr_factor * rr_avg) {
                bool found_sb = false;
                while (static_cast<double>(idx - qrs_mwi.back()) >
                       cfg_.searchback_rr_factor * mean_of_deque(rr_recent, default_rr)) {
                    const std::size_t sb_start = qrs_mwi.back() + refractory;
                    if (sb_start + refractory >= idx) {
                        break;
                    }
                    const std::size_t sb_end = idx - refractory;
                    std::size_t best_k = cands.size();
                    double best_v = thr2;
                    for (std::size_t k = ci; k > 0; --k) {
                        const auto& ck = cands[k - 1];
                        if (ck.idx < sb_start) {
                            break;
                        }
                        if (ck.idx <= sb_end && ck.val > best_v) {
                            best_v = ck.val;
                            best_k = k - 1;
                        }
                    }
                    if (best_k < cands.size()) {
                        const double sb_rr = static_cast<double>(cands[best_k].idx - qrs_mwi.back());
                        qrs_mwi.push_back(cands[best_k].idx);
                        qrs_mwi_val.push_back(best_v);
                        if (sb_rr >= min_rr_valid && sb_rr <= max_rr_valid) {
                            push_rr(rr_recent, sb_rr, 8);
                        }
                        spki = 0.25 * best_v + 0.75 * spki;
                        update_thresholds();
                        found_sb = true;
                    } else {
                        // Gentle decay so a transient spike cannot stall detection indefinitely.
                        spki = 0.75 * spki + 0.25 * std::max(val, npki);
                        update_thresholds();
                        break;
                    }
                }
                (void)found_sb;
            }
        }

        if (val >= thr1) {
            if (!qrs_mwi.empty()) {
                const std::size_t gap = idx - qrs_mwi.back();
                if (gap < refractory) {
                    if (val > qrs_mwi_val.back()) {
                        qrs_mwi.back() = idx;
                        qrs_mwi_val.back() = val;
                    }
                    continue;
                }
                const double rr = static_cast<double>(gap);
                if (rr >= min_rr_valid && rr <= max_rr_valid) {
                    push_rr(rr_recent, rr, 8);
                }
            }
            qrs_mwi.push_back(idx);
            qrs_mwi_val.push_back(val);
            spki = 0.125 * val + 0.875 * spki;
            update_thresholds();
        } else {
            npki = 0.125 * val + 0.875 * npki;
            update_thresholds();
        }
    }

    // 9. Refine each accepted MWI peak to local argmax |bandpass[i]|
    //    (handles both positive and negative/biphasic fetal QRS polarity).
    const std::size_t search_half = std::max<std::size_t>(
        1, static_cast<std::size_t>(std::llround(cfg_.search_window_ms * fs / 1000.0))
    );
    std::vector<std::size_t> refined;
    refined.reserve(qrs_mwi.size());
    for (std::size_t p : qrs_mwi) {
        const std::size_t lo = (p > search_half) ? (p - search_half) : 0;
        const std::size_t hi = std::min(n - 1, p + search_half);
        std::size_t best_i = p;
        double best_abs = std::abs(bp[p]);
        for (std::size_t i = lo; i <= hi; ++i) {
            const double a = std::abs(bp[i]);
            if (a > best_abs) {
                best_abs = a;
                best_i = i;
            }
        }
        if (!refined.empty() && best_i - refined.back() < refractory) {
            if (std::abs(bp[best_i]) > std::abs(bp[refined.back()])) {
                refined.back() = best_i;
            }
        } else {
            refined.push_back(best_i);
        }
    }

    return refined;
}

double QRSDetector::estimate_heart_rate_bpm(const std::vector<std::size_t>& r_peaks) const {
    if (r_peaks.size() < 2 || cfg_.sample_rate_hz <= 0.0) {
        return 0.0;
    }
    const double total_rr_samples = static_cast<double>(r_peaks.back() - r_peaks.front());
    const double mean_rr_sec =
        (total_rr_samples / static_cast<double>(r_peaks.size() - 1)) / cfg_.sample_rate_hz;
    return (mean_rr_sec > 0.0) ? (60.0 / mean_rr_sec) : 0.0;
}

double QRSDetector::estimate_median_heart_rate_bpm(const std::vector<std::size_t>& r_peaks) const {
    if (r_peaks.size() < 2 || cfg_.sample_rate_hz <= 0.0) {
        return 0.0;
    }
    std::vector<double> rrs;
    rrs.reserve(r_peaks.size() - 1);
    std::vector<double> all_rrs;
    all_rrs.reserve(r_peaks.size() - 1);
    for (std::size_t i = 1; i < r_peaks.size(); ++i) {
        if (r_peaks[i] <= r_peaks[i - 1]) {
            continue;
        }
        const double rr_sec = static_cast<double>(r_peaks[i] - r_peaks[i - 1]) / cfg_.sample_rate_hz;
        all_rrs.push_back(rr_sec);
        if (rr_sec >= 0.22 && rr_sec <= 1.0) {
            rrs.push_back(rr_sec);
        }
    }
    const double med_rr = compute_percentile(rrs.empty() ? all_rrs : rrs, 0.50);
    return (med_rr > 0.0) ? (60.0 / med_rr) : 0.0;
}

} // namespace fetal_ecg
