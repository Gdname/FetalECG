#include "data/DataReader.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace fetal_ecg {

namespace {

std::string trim(const std::string& s) {
    const std::size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
        return "";
    }
    const std::size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> tokens;
    std::stringstream ss(line);
    std::string item;
    while (std::getline(ss, item, ',')) {
        tokens.push_back(trim(item));
    }
    return tokens;
}

} // namespace

std::size_t SignalDataset::num_samples() const {
    if (column_names.empty()) {
        return 0;
    }
    auto it = columns.find(column_names.front());
    return (it == columns.end()) ? 0 : it->second.size();
}

bool SignalDataset::has_column(const std::string& name) const {
    return columns.find(name) != columns.end();
}

const std::vector<double>& SignalDataset::get_column(const std::string& name) const {
    auto it = columns.find(name);
    if (it == columns.end()) {
        throw std::out_of_range("Column not found in dataset: " + name);
    }
    return it->second;
}

SignalDataset DataReader::load_csv(const std::string& filepath, double sample_rate_hz) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open CSV file: " + filepath);
    }

    SignalDataset ds;
    ds.sample_rate_hz = sample_rate_hz;

    std::string header_line;
    if (!std::getline(file, header_line)) {
        throw std::runtime_error("CSV file is empty: " + filepath);
    }

    // Strip UTF-8 BOM if present
    if (header_line.size() >= 3 &&
        static_cast<unsigned char>(header_line[0]) == 0xEF &&
        static_cast<unsigned char>(header_line[1]) == 0xBB &&
        static_cast<unsigned char>(header_line[2]) == 0xBF) {
        header_line.erase(0, 3);
    }

    ds.column_names = split_csv_line(header_line);
    if (ds.column_names.empty()) {
        throw std::runtime_error("CSV header contains no columns: " + filepath);
    }

    const std::size_t num_cols = ds.column_names.size();
    std::vector<std::vector<double>> col_buffers(num_cols);

    std::string line;
    std::size_t line_no = 1;
    while (std::getline(file, line)) {
        ++line_no;
        if (trim(line).empty()) {
            continue;
        }
        auto fields = split_csv_line(line);
        if (fields.size() != num_cols) {
            throw std::runtime_error(
                "CSV column count mismatch at line " + std::to_string(line_no) +
                " in " + filepath + ": expected " + std::to_string(num_cols) +
                ", got " + std::to_string(fields.size())
            );
        }
        for (std::size_t c = 0; c < num_cols; ++c) {
            double val = 0.0;
            try {
                val = std::stod(fields[c]);
            } catch (const std::exception&) {
                throw std::runtime_error(
                    "Invalid numeric value at line " + std::to_string(line_no) +
                    ", column '" + ds.column_names[c] + "': '" + fields[c] + "'"
                );
            }
            if (!std::isfinite(val)) {
                throw std::runtime_error(
                    "Non-finite value at line " + std::to_string(line_no) +
                    ", column '" + ds.column_names[c] + "'"
                );
            }
            col_buffers[c].push_back(val);
        }
    }

    for (std::size_t c = 0; c < num_cols; ++c) {
        ds.columns[ds.column_names[c]] = std::move(col_buffers[c]);
    }

    // Infer sample rate from time_s column if present and > 1 sample
    if (ds.has_column("time_s") && ds.num_samples() >= 2) {
        const auto& t = ds.get_column("time_s");
        const double dt = t[1] - t[0];
        if (dt > 0.0) {
            ds.sample_rate_hz = 1.0 / dt;
        }
    }

    return ds;
}

void DataReader::save_csv(
    const std::string& filepath,
    const std::vector<std::string>& headers,
    const std::vector<std::vector<double>>& columns
) {
    if (headers.size() != columns.size() || headers.empty()) {
        throw std::invalid_argument("Headers and columns size mismatch in save_csv.");
    }
    const std::size_t n = columns.front().size();
    for (std::size_t c = 1; c < columns.size(); ++c) {
        if (columns[c].size() != n) {
            throw std::invalid_argument("All columns must have equal length in save_csv.");
        }
    }

    std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }

    std::ofstream out(filepath);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open CSV file for writing: " + filepath);
    }

    for (std::size_t c = 0; c < headers.size(); ++c) {
        if (c > 0) out << ',';
        out << headers[c];
    }
    out << '\n';

    out << std::fixed << std::setprecision(8);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t c = 0; c < columns.size(); ++c) {
            if (c > 0) out << ',';
            out << columns[c][i];
        }
        out << '\n';
    }
}

bool DataReader::validate_dataset(
    const SignalDataset& ds,
    const std::vector<std::string>& required_cols,
    std::string* err_msg
) {
    if (ds.num_samples() == 0) {
        if (err_msg) *err_msg = "Dataset contains zero samples.";
        return false;
    }
    const std::size_t expected_len = ds.num_samples();
    for (const auto& name : required_cols) {
        if (!ds.has_column(name)) {
            if (err_msg) *err_msg = "Missing required column: " + name;
            return false;
        }
        const auto& col = ds.get_column(name);
        if (col.size() != expected_len) {
            if (err_msg) *err_msg = "Column length mismatch for: " + name;
            return false;
        }
        for (double v : col) {
            if (!std::isfinite(v)) {
                if (err_msg) *err_msg = "Non-finite sample detected in column: " + name;
                return false;
            }
        }
    }
    return true;
}

} // namespace fetal_ecg
