#pragma once

#include "DataPreprocessor.h"
#include "DatasetSplitter.h"

#include <opencv2/ml.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

class RandomForest{
private:
    cv::Ptr<cv::ml::RTrees> model;

    int treeCount;
    int maxDepth;
    int minSampleCount;
    std::uint32_t seed;

    cv::Mat createSamples(const ProcessedDataset& dataset, const std::vector<std::size_t>& indices) const;
    cv::Mat createLabels(const ProcessedDataset& dataset, const std::vector<std::size_t>& indices) const;

public:
    RandomForest( int treeCount = 100, int maxDepth = 20, int minSampleCount = 2, std::uint32_t seed = 42);

    bool train(const ProcessedDataset& dataset, const DatasetSplit& split);
    bool predict(const ProcessedDataset& dataset, const std::vector<std::size_t>& indices, std::vector<std::uint8_t>& predictions);

    bool isTrained() const;
};