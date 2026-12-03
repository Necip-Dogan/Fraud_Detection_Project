#include "XGBoost.h"
#include "Config.h"

#include <stdexcept>
#include <string>
#include <limits>
#include <algorithm>

namespace {
class DMatrixGuard {
public:
    DMatrixGuard() = default;
    ~DMatrixGuard() {
        if (handle_ != nullptr) { XGDMatrixFree(handle_); }
    }
    DMatrixGuard(const DMatrixGuard&) = delete;
    DMatrixGuard& operator=(const DMatrixGuard&) = delete;

    DMatrixHandle get() const { return handle_; }
    DMatrixHandle* out() { return &handle_; }
private:
    DMatrixHandle handle_ = nullptr;
};

}

XGBoost::XGBoost(){
    checkXGBoost(XGBoosterCreate(nullptr, 0, &booster_));
}

XGBoost::~XGBoost(){
    if (booster_ != nullptr) {
        XGBoosterFree(booster_);
        booster_ = nullptr;
    }
}

void XGBoost::checkXGBoost(int result){
    if(result != 0){
        const char* errorMsg = XGBGetLastError();
        throw std::runtime_error(std::string(errorMsg != nullptr ? errorMsg : "Unknown XGBoost error"));
    }
}

bool XGBoost::train(const ProcessedDataset& dataset, const std::vector<std::size_t>& trainIndices){
    cv::Mat trainData;
    cv::Mat trainLabels;

    isTrained_ = false;

    if (!createMatrices(dataset, trainIndices, trainData, &trainLabels)) return false;

    DMatrixGuard dtrain;
    checkXGBoost(XGDMatrixCreateFromMat(trainData.ptr<float>(), trainData.rows, trainData.cols, std::numeric_limits<float>::quiet_NaN(), dtrain.out()));

    if(trainData.rows != trainLabels.total())
        throw std::runtime_error("Number of rows in trainData must match number of elements in trainLabels");

    checkXGBoost(XGDMatrixSetFloatInfo(dtrain.get(), "label", trainLabels.ptr<float>(), trainLabels.total()));

    checkXGBoost(XGBoosterSetParam(booster_, "objective", "binary:logistic"));
    checkXGBoost(XGBoosterSetParam(booster_, "eval_metric", "logloss"));
    checkXGBoost(XGBoosterSetParam(booster_, "tree_method", "hist"));
    checkXGBoost(XGBoosterSetParam(booster_, "device", XGB_DEVICE));
    checkXGBoost(XGBoosterSetParam(booster_, "max_depth", std::to_string(XGB_MAX_DEPTH).c_str()));
    checkXGBoost(XGBoosterSetParam(booster_, "eta", std::to_string(XGB_ETA).c_str()));
    checkXGBoost(XGBoosterSetParam(booster_, "scale_pos_weight", std::to_string(XGB_SCALE_POS_WEIGHT).c_str()));
    checkXGBoost(XGBoosterSetParam(booster_, "seed", std::to_string(SEED).c_str()));

    int numBoostRound = XGB_NUM_BOOST_ROUND;
    for(int i = 0; i < numBoostRound; ++i){
        checkXGBoost(XGBoosterUpdateOneIter(booster_, i, dtrain.get()));
    }

    isTrained_ = true;

    return true;
}

std::vector<float> XGBoost::predictProbabilities(const cv::Mat& testData) const{

    DMatrixGuard dtest;
    checkXGBoost(XGDMatrixCreateFromMat(testData.ptr<float>(), testData.rows, testData.cols, std::numeric_limits<float>::quiet_NaN(), dtest.out()));

    bst_ulong const* outShape = nullptr;
    bst_ulong outDim = 0;
    float const* outResult = nullptr;

    const char* config = R"({"type":0,"training":false,"iteration_begin":0,"iteration_end":0,"strict_shape":false})";

    checkXGBoost(XGBoosterPredictFromDMatrix(booster_, dtest.get(), config, &outShape, &outDim, &outResult));

    bst_ulong outputCount = 1;
    for(bst_ulong i = 0; i < outDim; ++i){
        outputCount *= outShape[i];
    }
    if(outputCount != static_cast<bst_ulong>(testData.rows))
        throw std::runtime_error("Unexpected output size from XGBoost prediction");

    std::vector<float>probabilities;
    probabilities.reserve(outputCount);
    for(bst_ulong i = 0; i < outputCount; ++i){
        probabilities.push_back(outResult[i]);
    }

    return probabilities;
}

std::vector<float> XGBoost::predictScores(const ProcessedDataset& processedDataset, const std::vector<std::size_t>& indices) const {
    if(!isTrained())
        throw std::runtime_error("XGBoost model is not trained. Call train() before predict().");

    cv::Mat testData;

    if (!createMatrices(processedDataset, indices, testData))
        throw std::runtime_error("Failed to create XGBoost test matrix");

    return predictProbabilities(testData);
}

std::vector<std::uint8_t> XGBoost::predict(const ProcessedDataset& processedDataset, const std::vector<std::size_t>& testIndices, float threshold) const{
    const std::vector<float> probabilities = predictScores(processedDataset, testIndices);

    std::vector<std::uint8_t> predictions;
    predictions.reserve(probabilities.size());

    for(const float prob : probabilities){
        predictions.push_back(prob >= threshold ? 1 : 0);
    }
    return predictions;
}

bool XGBoost::createMatrices(const ProcessedDataset& dataset, const std::vector<std::size_t>& indices, cv::Mat& featuresMat, cv::Mat* labels){
    if (indices.empty()) return false;
    if (dataset.featureCount == 0) return false;

    featuresMat.create(static_cast<int>(indices.size()), static_cast<int>(dataset.featureCount), CV_32F);
    if(labels != nullptr)
        labels->create(static_cast<int>(indices.size()), 1, CV_32F);
    
    for(std::size_t i = 0; i < indices.size(); ++i){
        const std::size_t datasetRow = indices[i];

        if(datasetRow>= dataset.labels.size()) return false;

        const std::size_t rowOffset = datasetRow * dataset.featureCount;
        if(rowOffset + dataset.featureCount > dataset.features.size())
            return false;

        std::copy_n(&dataset.features[rowOffset], dataset.featureCount, featuresMat.ptr<float>(static_cast<int>(i)));

        if(labels != nullptr){
            labels->at<float>(static_cast<int>(i), 0) = static_cast<float>(dataset.labels[datasetRow]);
        }
    }
    return true;
}

bool XGBoost::isTrained() const {
    return booster_ != nullptr && isTrained_;
}