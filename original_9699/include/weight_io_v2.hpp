#pragma once

#include "thermo_params.hpp"

#include <filesystem>

namespace thermo {

// Independent reader for the THERMO_WGT_V1 format.  Keeping this small reader
// separate prevents the paper-v2 extractor from linking the legacy extraction
// implementations solely to load a weight file.
ThermoWeights load_thermo_weights_binary_v2(const std::filesystem::path& path);

} // namespace thermo
