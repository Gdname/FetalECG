#pragma once

#include <string>

namespace fetal_ecg {

class ExperimentRunner {
public:
    explicit ExperimentRunner(const std::string& project_root);

    // Data integrity check & Experiment 0 (synthetic ground-truth validation)
    bool run_data_reader_test() const;
    bool run_experiment0_synthetic() const;

    // FECGSYNDB benchmark suite (Exp 1-4 & 4B):
    // Exp 1 (LMS parameter sweep), Exp 2 (RLS parameter sweep + delta check),
    // Exp 3 (fair LMS vs RLS comparison across orders M = 8, 16, 32, 64),
    // Exp 4 (1-Ref vs 2-Ref on Ch 20 & Ch 21),
    // and Exp 4B (cross-noise robustness across snr00dB / snr06dB / snr12dB).
    bool run_fecgsyndb_benchmarks() const;

    // Exp 5: Fetal QRS R-peak detection benchmark (Se, PPV, F1, MAE, FHR error)
    // across Raw d(n), 1/2-Ref LMS & RLS, and f_true oracle on snr00/06/12dB (Ch 20 & 21).
    bool run_experiment5_qrs() const;

    // Exp 6: Real clinical dataset validation (Data in Brief 2020, 21 records x 15 s @ 256 Hz).
    // Evaluates Raw, 1/2/3-Ref LMS & RLS, and authors' reference extraction via R-peak Se/PPV/F1/MAE/FHR
    // against expert annotations (no waveform SNR/RMSE since no true fECG waveform exists).
    bool run_experiment6_real2020() const;

private:
    std::string project_root_;
};

} // namespace fetal_ecg
