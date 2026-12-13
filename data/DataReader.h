#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace fetal_ecg {

struct SignalDataset {
    double sample_rate_hz = 250.0;
    std::vector<std::string> column_names;
    std::unordered_map<std::string, std::vector<double>> columns;

    std::size_t num_samples() const;
    bool has_column(const std::string& name) const;
    const std::vector<double>& get_column(const std::string& name) const;
};

class DataReader {
public:
    // Load multi-column CSV with header row into SignalDataset.
    static SignalDataset load_csv(const std::string& filepath, double sample_rate_hz = 250.0);

    // Save columns (each vector has equal length N) into a CSV file with header.
    static void save_csv(
        const std::string& filepath,
        const std::vector<std::string>& headers,
        const std::vector<std::vector<double>>& columns
    );

    // Validate required columns exist, share length, and contain only finite values.
    static bool validate_dataset(
        const SignalDataset& ds,
        const std::vector<std::string>& required_cols,
        std::string* err_msg = nullptr
    );
};

} // namespace fetal_ecg
