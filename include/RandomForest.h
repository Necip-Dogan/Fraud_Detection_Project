#pragma once

#include "DataPreprocessor.h"
#include "Config.h"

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
    RandomForest( int treeCount = RF_TREE_COUNT, int maxDepth = RF_MAX_DEPTH, int minSampleCount = RF_MIN_SAMPLE_COUNT, std::uint32_t seed = SEED);

    bool train(const ProcessedDataset& dataset, const std::vector<std::size_t>& trainIndices);
    bool predict(const ProcessedDataset& processedDataset, const std::vector<std::size_t>& indices, std::vector<std::uint8_t>& predictions) const;
    bool predictScores(const ProcessedDataset& processedDataset, const std::vector<std::size_t>& indices, std::vector<float>& scores) const;
    bool isTrained() const;
};