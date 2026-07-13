#pragma once

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

namespace thermo {

class CsvWriter {
public:
    explicit CsvWriter(const std::filesystem::path& path) : out_(path) {
        if (!out_) throw std::runtime_error("Cannot open CSV for writing: " + path.string());
        out_ << std::setprecision(17);
    }

    void row(const std::vector<std::string>& cols) {
        for (std::size_t i = 0; i < cols.size(); ++i) {
            if (i) out_ << ',';
            out_ << cols[i];
        }
        out_ << '\n';
    }

    template <typename... Args>
    void values(const Args&... args) {
        bool first = true;
        ((out_ << (first ? "" : ",") << args, first = false), ...);
        out_ << '\n';
    }

private:
    std::ofstream out_;
};

inline std::string nan_string() { return "nan"; }

} // namespace thermo
