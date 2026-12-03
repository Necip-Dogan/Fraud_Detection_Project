#pragma once

#include "DataPreprocessor.h"
#include <string>
#include <cstdint>
#include <vector>

class Pipeline {
public:
    static bool run(
        const std::string& filePath,
        const std::string& datasetName,
        DatasetType datasetType,
        std::size_t featureCount,
        std::size_t reserveRowCount,
        float xgbThreshold
    );
private:
    static bool filterIndicesByLabel(
        const std::vector<std::uint8_t>& labels,
        const std::vector<std::size_t>& indices,
        std::uint8_t label,
        std::vector<std::size_t>& filteredIndices);
};