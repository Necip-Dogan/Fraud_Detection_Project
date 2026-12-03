#pragma once

#include "DataPreprocessor.h"
#include "Config.h"

#include "xgboost/c_api.h"
#include "opencv2/core.hpp"

#include <vector>

class XGBoost {
private:
    BoosterHandle booster_ = nullptr;
    bool isTrained_ = false;

    static void checkXGBoost(int result);

    static bool createMatrices(const ProcessedDataset& dataset, const std::vector<std::size_t>& indices, cv::Mat& featuresMat, cv::Mat* labels = nullptr);
    std::vector<float> predictProbabilities(const cv::Mat& testData) const;
public:
    XGBoost();
    ~XGBoost();

    XGBoost(const XGBoost&) = delete;
    XGBoost& operator=(const XGBoost&) = delete;

    bool train(const ProcessedDataset& dataset, const std::vector<std::size_t>& trainIndices);

    std::vector<float> predictScores(const ProcessedDataset& processedDataset, const std::vector<std::size_t>& indices) const;
    std::vector<std::uint8_t> predict(const ProcessedDataset& processedDataset, const std::vector<std::size_t>& testIndices, float threshold = XGB_THRESHOLD_BALANCED) const;

    bool isTrained() const;
};