#include "experiments/ExperimentRunner.h"

#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    std::string mode = "all";
    std::string project_root = ".";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--mode" || arg == "-m") && i + 1 < argc) {
            mode = argv[++i];
        } else if ((arg == "--root" || arg == "-r") && i + 1 < argc) {
            project_root = argv[++i];
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: fetal_ecg [--mode data|exp0|exp1-4|exp5|exp6|all] [--root <project_root>]\n"
                      << "  data    Validate processed FECGSYNDB CSV files\n"
                      << "  exp0    Run Experiment 0 (synthetic ground-truth validation)\n"
                      << "  exp1-4  Run Experiments 1-4 & 4B on FECGSYNDB\n"
                      << "  exp5    Run Experiment 5 (fetal QRS R-peak detection on FECGSYNDB)\n"
                      << "  exp6    Run Experiment 6 (real clinical dataset validation, 2020)\n"
                      << "  all     Run data validation and Experiments 0-6 (default)\n";
            return 0;
        }
    }

    if (!std::filesystem::exists(std::filesystem::path(project_root) / "data")) {
        if (std::filesystem::exists(std::filesystem::path(project_root) / "../data")) {
            project_root = (std::filesystem::path(project_root) / "..").lexically_normal().string();
        }
    }

    fetal_ecg::ExperimentRunner runner(project_root);

    bool ok = true;
    if (mode == "data") {
        ok = runner.run_data_reader_test();
    } else if (mode == "exp0") {
        ok = runner.run_experiment0_synthetic();
    } else if (mode == "exp1-4") {
        ok = runner.run_fecgsyndb_benchmarks();
    } else if (mode == "exp5") {
        ok = runner.run_experiment5_qrs();
    } else if (mode == "exp6") {
        ok = runner.run_experiment6_real2020();
    } else if (mode == "all") {
        ok = runner.run_data_reader_test() &&
             runner.run_experiment0_synthetic() &&
             runner.run_fecgsyndb_benchmarks() &&
             runner.run_experiment5_qrs() &&
             runner.run_experiment6_real2020();
    } else {
        std::cerr << "Unknown mode: " << mode << "\n"
                  << "Valid modes: data, exp0, exp1-4, exp5, exp6, all\n";
        return 1;
    }

    return ok ? 0 : 1;
}
