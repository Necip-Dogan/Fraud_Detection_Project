#pragma once

#include "Metrics.h"
#include <string>
#include <string_view>

struct DatasetStats {
    std::size_t totalRows = 0;
    std::size_t normalCount = 0;
    std::size_t fraudCount = 0;
};

class DataReporter {
public:
    static void printStats (std::string_view datasetName, const DatasetStats& datasetStats);
    static void printMetrics (const std::string& label, const ClassificationMetrics& metrics);
};