#pragma once

#include "DataPreprocessor.h"

#include "xgboost/c_api.h"
#include "opencv2/core.hpp"

#include <vector>

class XGBoost {
private:
    BoosterHandle booster_ = nullptr;

    static void checkXGBoost(int result);

    //For main.cpp
    static bool createMatrices(const ProcessedDataset& dataset, const std::vector<std::size_t>& indices, cv::Mat& featuresMat, cv::Mat* labels = nullptr);
public:
    XGBoost();
    ~XGBoost();

    XGBoost(const XGBoost&) = delete;
    XGBoost& operator=(const XGBoost&) = delete;

    void train(const cv::Mat& trainData, const cv::Mat& trainLabels);
    std::vector<float> predictProbabilities(const cv::Mat& testData) const;
    std::vector<std::uint8_t> predict(const cv::Mat& testData, float threshold = 0.5f) const;

    //For main.cpp
    bool train(const ProcessedDataset& dataset, const std::vector<std::size_t>& trainIndices);
    std::vector<std::uint8_t> predict(const ProcessedDataset& dataset, const std::vector<std::size_t>& testIndices, float threshold = 0.5f) const;
};