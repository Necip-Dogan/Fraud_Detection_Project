#pragma once

#include "DataPreprocessor.h"
#include <string>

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
};