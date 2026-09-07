#pragma once

#include "DataLoader.h"
#include <string_view>

class DataReporter {
public:
    static void printStats (std::string_view datasetName, const DatasetStats& datasetStats);
};