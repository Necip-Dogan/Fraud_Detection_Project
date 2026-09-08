#include "XGBoost.h"

#include <stdexcept>
#include <string>
#include <limits>
#include <chrono>
#include <iostream>
#include <iomanip>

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

    // ---- Train matrix creation ----
    auto tMatrixStart = std::chrono::steady_clock::now();

    if (!createMatrices(dataset, trainIndices, trainData, &trainLabels)) return false;

    auto tMatrixEnd = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6)
              << "  Train matrix creation     : "
              << std::chrono::duration<double>(tMatrixEnd - tMatrixStart).count() << " s\n";

    // ---- XGBoost training total (sub-timings printed inside) ----
    auto tTrainStart = std::chrono::steady_clock::now();

    // ---- A) Train data preparation (convertTo + clone) ----
    auto t0 = std::chrono::steady_clock::now();

    cv::Mat dataFloat;
    cv::Mat labelsFloat;
    trainData.convertTo(dataFloat, CV_32F);
    trainLabels.convertTo(labelsFloat, CV_32F);

    if(!dataFloat.isContinuous())
        dataFloat = dataFloat.clone();
    if(!labelsFloat.isContinuous())
        labelsFloat = labelsFloat.clone();

    auto t1 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6)
              << "  Train data preparation    : "
              << std::chrono::duration<double>(t1 - t0).count() << " s\n";

    // ---- B) Train DMatrix creation ----
    DMatrixHandle dtrain = nullptr;
    checkXGBoost(XGDMatrixCreateFromMat(dataFloat.ptr<float>(), dataFloat.rows, dataFloat.cols, std::numeric_limits<float>::quiet_NaN(), &dtrain));

    auto t2 = std::chrono::steady_clock::now();
    std::cout << "  Train DMatrix creation    : "
              << std::chrono::duration<double>(t2 - t1).count() << " s\n";

    // ---- C) Train label setup ----
    if(dataFloat.rows != labelsFloat.total())
        throw std::runtime_error("Number of rows in trainData must match number of elements in trainLabels");

    checkXGBoost(XGDMatrixSetFloatInfo(dtrain, "label", labelsFloat.ptr<float>(), labelsFloat.total()));

    auto t3 = std::chrono::steady_clock::now();
    std::cout << "  Train label setup         : "
              << std::chrono::duration<double>(t3 - t2).count() << " s\n";

    // ---- D) XGBoost parameter setup ----
    checkXGBoost(XGBoosterSetParam(booster_, "objective", "binary:logistic"));
    checkXGBoost(XGBoosterSetParam(booster_, "eval_metric", "logloss"));
    checkXGBoost(XGBoosterSetParam(booster_, "tree_method", "hist"));
    checkXGBoost(XGBoosterSetParam(booster_, "device", "cuda"));
    checkXGBoost(XGBoosterSetParam(booster_, "max_depth", "6"));
    checkXGBoost(XGBoosterSetParam(booster_, "eta", "0.3"));
    checkXGBoost(XGBoosterSetParam(booster_, "scale_pos_weight", "1.6"));

    auto t4 = std::chrono::steady_clock::now();
    std::cout << "  XGBoost parameter setup   : "
              << std::chrono::duration<double>(t4 - t3).count() << " s\n";

    // ---- E) Boosting loop ----
    int numBoostRound = 100;
    for(int i = 0; i < numBoostRound; ++i){
        checkXGBoost(XGBoosterUpdateOneIter(booster_, i, dtrain));
    }

    auto t5 = std::chrono::steady_clock::now();
    std::cout << "  Boosting loop             : "
              << std::chrono::duration<double>(t5 - t4).count() << " s\n";

    checkXGBoost(XGDMatrixFree(dtrain));

    auto tTrainEnd = std::chrono::steady_clock::now();
    std::cout << "  XGBoost training total    : "
              << std::chrono::duration<double>(tTrainEnd - tTrainStart).count() << " s\n";

    return true;
}

std::vector<float> XGBoost::predictProbabilities(const cv::Mat& testData) const{
    // ---- A) Prediction data preparation (convertTo + clone) ----
    auto t0 = std::chrono::steady_clock::now();

    cv::Mat dataFloat;
    testData.convertTo(dataFloat, CV_32F);

    if(!dataFloat.isContinuous())
        dataFloat = dataFloat.clone();

    auto t1 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6)
              << "  Prediction data prep      : "
              << std::chrono::duration<double>(t1 - t0).count() << " s\n";

    // ---- B) Test DMatrix creation ----
    DMatrixHandle dtest = nullptr;
    checkXGBoost(XGDMatrixCreateFromMat(dataFloat.ptr<float>(), dataFloat.rows, dataFloat.cols, std::numeric_limits<float>::quiet_NaN(), &dtest));

    auto t2 = std::chrono::steady_clock::now();
    std::cout << "  Test DMatrix creation     : "
              << std::chrono::duration<double>(t2 - t1).count() << " s\n";

    // ---- C) Booster prediction ----
    bst_ulong const* outShape = nullptr;
    bst_ulong outDim = 0;
    float const* outResult = nullptr;

    const char* config = R"({"type":0,"training":false,"iteration_begin":0,"iteration_end":0,"strict_shape":false})";

    checkXGBoost(XGBoosterPredictFromDMatrix(booster_, dtest, config, &outShape, &outDim, &outResult));

    auto t3 = std::chrono::steady_clock::now();
    std::cout << "  Booster prediction        : "
              << std::chrono::duration<double>(t3 - t2).count() << " s\n";

    // ---- D) Probability vector creation ----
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

    auto t4 = std::chrono::steady_clock::now();
    std::cout << "  Probability vector create : "
              << std::chrono::duration<double>(t4 - t3).count() << " s\n";

    checkXGBoost(XGDMatrixFree(dtest));

    return probabilities;
}

std::vector<std::uint8_t> XGBoost::predict(const ProcessedDataset& dataset, const std::vector<std::size_t>& testIndices, float threshold) const{
    cv::Mat testData;

    // ---- Test matrix creation ----
    auto tMatrixStart = std::chrono::steady_clock::now();

    if (!createMatrices(dataset, testIndices, testData))
        throw std::runtime_error("Failed to create XGBoost test matrix");

    auto tMatrixEnd = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6)
              << "  Test matrix creation      : "
              << std::chrono::duration<double>(tMatrixEnd - tMatrixStart).count() << " s\n";

    // ---- XGBoost prediction total (sub-timings printed inside) ----
    auto tPredStart = std::chrono::steady_clock::now();

    std::vector<float> probabilities = predictProbabilities(testData);

    // ---- Threshold conversion ----
    auto t0 = std::chrono::steady_clock::now();

    std::vector<std::uint8_t> predictions;
    predictions.reserve(probabilities.size());
    for(float prob : probabilities){
        predictions.push_back(prob >= threshold ? 1 : 0);
    }

    auto t1 = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(6)
              << "  Threshold conversion      : "
              << std::chrono::duration<double>(t1 - t0).count() << " s\n";

    auto tPredEnd = std::chrono::steady_clock::now();
    std::cout << "  XGBoost prediction total  : "
              << std::chrono::duration<double>(tPredEnd - tPredStart).count() << " s\n";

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