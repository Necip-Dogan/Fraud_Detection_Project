#pragma once

#include "Config.h"

#include <cstddef>
#include <vector>
#include <cstdint>

struct DatasetSplit {
    std::vector<std::size_t> trainIndices;
    std::vector<std::size_t> validationIndices;
    std::vector<std::size_t> testIndices;
};

class DatasetSplitter {
public:
    static bool stratifiedSplit(const std::vector<std::uint8_t>& labels, double trainRatio, double validationRatio, DatasetSplit& split, std::uint32_t seed = SEED);
};