#include "mnist_loader.hpp"

#include <fstream>
#include <cctype>
#include <stdexcept>
#include <string>

namespace thermo {

namespace {

std::uint32_t read_be_u32(std::ifstream& f) {
    unsigned char b[4];
    f.read(reinterpret_cast<char*>(b), 4);
    if (!f) throw std::runtime_error("Unexpected EOF while reading IDX header.");
    return (static_cast<std::uint32_t>(b[0]) << 24) |
           (static_cast<std::uint32_t>(b[1]) << 16) |
           (static_cast<std::uint32_t>(b[2]) << 8) |
           static_cast<std::uint32_t>(b[3]);
}

} // namespace

MnistDataset load_mnist_idx(
    const std::filesystem::path& images_path,
    const std::filesystem::path& labels_path,
    std::size_t max_images) {

    std::ifstream img(images_path, std::ios::binary);
    if (!img) throw std::runtime_error("Cannot open MNIST image file: " + images_path.string());
    std::ifstream lab(labels_path, std::ios::binary);
    if (!lab) throw std::runtime_error("Cannot open MNIST label file: " + labels_path.string());

    const std::uint32_t img_magic = read_be_u32(img);
    const std::uint32_t img_count = read_be_u32(img);
    const std::uint32_t rows = read_be_u32(img);
    const std::uint32_t cols = read_be_u32(img);
    if (img_magic != 2051) throw std::runtime_error("Invalid MNIST image magic number.");

    const std::uint32_t lab_magic = read_be_u32(lab);
    const std::uint32_t lab_count = read_be_u32(lab);
    if (lab_magic != 2049) throw std::runtime_error("Invalid MNIST label magic number.");
    if (img_count != lab_count) throw std::runtime_error("MNIST image/label count mismatch.");

    std::size_t n = img_count;
    if (max_images > 0 && max_images < n) n = max_images;

    MnistDataset ds;
    ds.rows = static_cast<int>(rows);
    ds.cols = static_cast<int>(cols);
    ds.images.resize(n);
    ds.labels.resize(n);

    const std::size_t pixels = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    std::vector<unsigned char> buf(pixels);
    for (std::size_t i = 0; i < n; ++i) {
        img.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(pixels));
        if (!img) throw std::runtime_error("Unexpected EOF while reading MNIST image data.");
        unsigned char label = 0;
        lab.read(reinterpret_cast<char*>(&label), 1);
        if (!lab) throw std::runtime_error("Unexpected EOF while reading MNIST label data.");
        ds.labels[i] = label;
        ds.images[i].resize(pixels);
        for (std::size_t k = 0; k < pixels; ++k) ds.images[i][k] = static_cast<double>(buf[k]) / 255.0;
    }
    return ds;
}


namespace {

std::vector<std::string> split_csv_simple(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool in_quotes = false;
    for (char ch : line) {
        if (ch == '"') { in_quotes = !in_quotes; continue; }
        if (ch == ',' && !in_quotes) { out.push_back(cur); cur.clear(); }
        else cur.push_back(ch);
    }
    out.push_back(cur);
    return out;
}

std::string trim_copy(std::string s) {
    auto is_ws = [](unsigned char c){ return c==' ' || c=='\t' || c=='\r' || c=='\n'; };
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_ws(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

bool looks_like_number(const std::string& x) {
    try { std::size_t pos = 0; (void)std::stod(x, &pos); return pos == x.size(); }
    catch (...) { return false; }
}

std::vector<int> load_label_csv_simple(const std::filesystem::path& labels_path, std::size_t max_samples) {
    std::ifstream in(labels_path);
    if (!in) throw std::runtime_error("Cannot open CSV label file: " + labels_path.string());
    std::vector<int> labels;
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cells = split_csv_simple(line);
        if (cells.empty()) continue;
        for (auto& c : cells) c = trim_copy(c);
        if (first && !looks_like_number(cells[0])) { first = false; continue; }
        first = false;
        std::string v = cells.size() == 1 ? cells[0] : cells.back();
        labels.push_back(std::stoi(v));
        if (max_samples > 0 && labels.size() >= max_samples) break;
    }
    return labels;
}

} // namespace

MnistDataset load_csv_dataset(
    const std::filesystem::path& features_path,
    const std::filesystem::path& labels_path,
    std::size_t max_samples,
    double scale) {

    std::ifstream in(features_path);
    if (!in) throw std::runtime_error("Cannot open CSV feature file: " + features_path.string());

    std::string header;
    if (!std::getline(in, header)) throw std::runtime_error("Empty CSV feature file: " + features_path.string());
    auto cols = split_csv_simple(header);
    for (auto& c : cols) c = trim_copy(c);
    if (cols.empty()) throw std::runtime_error("CSV feature file has empty header");

    int index_col = -1;
    int label_col = -1;
    for (int i = 0; i < static_cast<int>(cols.size()); ++i) {
        std::string c = cols[static_cast<std::size_t>(i)];
        for (char& ch : c) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (c == "index" || c == "idx" || c == "id") index_col = i;
        if (c == "label" || c == "y" || c == "target" || c == "class") label_col = i;
    }

    std::vector<int> external_labels;
    if (!labels_path.empty()) external_labels = load_label_csv_simple(labels_path, max_samples);
    if (label_col < 0 && labels_path.empty()) {
        throw std::runtime_error("CSV input must contain a label/y/target column or use --csv-labels/--data-y");
    }

    std::vector<int> feature_cols;
    for (int i = 0; i < static_cast<int>(cols.size()); ++i) {
        if (i == index_col || i == label_col) continue;
        feature_cols.push_back(i);
    }
    if (feature_cols.empty()) throw std::runtime_error("CSV feature file has no feature columns");

    MnistDataset ds;
    ds.rows = 1;
    ds.cols = static_cast<int>(feature_cols.size());

    std::string line;
    std::size_t row = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto cells = split_csv_simple(line);
        for (auto& c : cells) c = trim_copy(c);
        if (cells.size() < cols.size()) throw std::runtime_error("CSV row has fewer columns than header near row " + std::to_string(row));

        int y = 0;
        if (label_col >= 0) y = std::stoi(cells[static_cast<std::size_t>(label_col)]);
        else {
            if (row >= external_labels.size()) throw std::runtime_error("Not enough labels in label CSV");
            y = external_labels[row];
        }
        if (y < 0 || y > 255) throw std::runtime_error("Label out of range [0,255]: " + std::to_string(y));

        std::vector<double> x(static_cast<std::size_t>(feature_cols.size()), 0.0);
        for (std::size_t j = 0; j < feature_cols.size(); ++j) {
            x[j] = std::stod(cells[static_cast<std::size_t>(feature_cols[j])]) * scale;
        }
        ds.images.push_back(std::move(x));
        ds.labels.push_back(static_cast<std::uint8_t>(y));
        ++row;
        if (max_samples > 0 && row >= max_samples) break;
    }
    if (!external_labels.empty() && ds.images.size() > external_labels.size()) {
        throw std::runtime_error("CSV feature/label count mismatch");
    }
    return ds;
}

} // namespace thermo
