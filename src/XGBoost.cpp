#include "XGBoost.h"

#include <stdexcept>
#include <string>
#include <limits>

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

void XGBoost::train(const cv::Mat& trainData, const cv::Mat& trainLabels){
    cv::Mat dataFloat;
    cv::Mat labelsFloat;
    trainData.convertTo(dataFloat, CV_32F);
    trainLabels.convertTo(labelsFloat, CV_32F);

    if(!dataFloat.isContinuous())
        dataFloat = dataFloat.clone();
    if(!labelsFloat.isContinuous())
        labelsFloat = labelsFloat.clone();

    DMatrixHandle dtrain = nullptr;
    checkXGBoost(XGDMatrixCreateFromMat(dataFloat.ptr<float>(), dataFloat.rows, dataFloat.cols, std::numeric_limits<float>::quiet_NaN(), &dtrain));

    if(dataFloat.rows != labelsFloat.total())
        throw std::runtime_error("Number of rows in trainData must match number of elements in trainLabels");

    checkXGBoost(XGDMatrixSetFloatInfo(dtrain, "label", labelsFloat.ptr<float>(), labelsFloat.total()));

    checkXGBoost(XGBoosterSetParam(booster_, "objective", "binary:logistic"));
    checkXGBoost(XGBoosterSetParam(booster_, "eval_metric", "logloss"));
    checkXGBoost(XGBoosterSetParam(booster_, "tree_method", "hist"));
    checkXGBoost(XGBoosterSetParam(booster_, "max_depth", "6"));
    checkXGBoost(XGBoosterSetParam(booster_, "eta", "0.3"));
    checkXGBoost(XGBoosterSetParam(booster_, "scale_pos_weight", "1.6"));
    
    int numBoostRound = 100;
    for(int i = 0; i < numBoostRound; ++i){
        checkXGBoost(XGBoosterUpdateOneIter(booster_, i, dtrain));
    }
    checkXGBoost(XGDMatrixFree(dtrain));
}

std::vector<float> XGBoost::predictProbabilities(const cv::Mat& testData) const{
    cv::Mat dataFloat;
    testData.convertTo(dataFloat, CV_32F);

    if(!dataFloat.isContinuous())
        dataFloat = dataFloat.clone();

    DMatrixHandle dtest = nullptr;
    checkXGBoost(XGDMatrixCreateFromMat(dataFloat.ptr<float>(), dataFloat.rows, dataFloat.cols, std::numeric_limits<float>::quiet_NaN(), &dtest));

    bst_ulong const* outShape = nullptr;
    bst_ulong outDim = 0;
    float const* outResult = nullptr;

    const char* config = R"({"type":0,"training":false,"iteration_begin":0,"iteration_end":0,"strict_shape":false})";

    checkXGBoost(XGBoosterPredictFromDMatrix(booster_, dtest, config, &outShape, &outDim, &outResult));

    bst_ulong outputCount = 1;
    for(bst_ulong i = 0; i < outDim; ++i){
        outputCount *= outShape[i];
    }
    if(outputCount != static_cast<bst_ulong>(dataFloat.rows))
        throw std::runtime_error("Unexpected output size from XGBoost prediction");
    
    std::vector<float>probabilities;
    probabilities.reserve(outputCount);
    for(bst_ulong i = 0; i < outputCount; ++i){
        probabilities.push_back(outResult[i]);
    }
    checkXGBoost(XGDMatrixFree(dtest));

    return probabilities;
}

std::vector<uint8_t> XGBoost::predict(const cv::Mat& testData, float threshold) const{
    std::vector<float> probabilities = predictProbabilities(testData);
    std::vector<std::uint8_t> predictions;
    predictions.reserve(probabilities.size());
    for(float prob : probabilities){
        predictions.push_back(prob >= threshold ? 1 : 0);
    }
    return predictions;
}

// For main.cpp
bool XGBoost::train(const ProcessedDataset& dataset, const std::vector<std::size_t>& trainIndices){
    cv::Mat trainData;
    cv::Mat trainLabels;

    if (!createMatrices(dataset,trainIndices,trainData,&trainLabels)) return false;

    train(trainData, trainLabels);
    return true;
}

std::vector<std::uint8_t> XGBoost::predict(const ProcessedDataset& dataset, const std::vector<std::size_t>& testIndices, float threshold) const{
    cv::Mat testData;

    if (!createMatrices(dataset, testIndices,testData))
        throw std::runtime_error("Failed to create XGBoost test matrix");

    return predict(testData, threshold);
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

        for(std::size_t j = 0; j < dataset.featureCount; ++j){
            const std::size_t featureIndex = datasetRow * dataset.featureCount + j;

            if(featureIndex >= dataset.features.size()) return false;

            featuresMat.at<float>(static_cast<int>(i), static_cast<int>(j)) =static_cast<float>(dataset.features[featureIndex]);
        }
        if(labels != nullptr){
            labels->at<float>(static_cast<int>(i), 0) = static_cast<float>(dataset.labels[datasetRow]);
        }
    }
    return true;
}