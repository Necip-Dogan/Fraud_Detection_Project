#include "Pipeline.h"
#include "Config.h"
#include "DataReporter.h"
#include "DatasetSplitter.h"
#include "Metrics.h"
#include "RandomForest.h"
#include "XGBoost.h"

#include <fstream>
#include <iostream>

bool Pipeline::run(
    const std::string& filePath,
    const std::string& datasetName,
    DatasetType datasetType,
    std::size_t featureCount,
    std::size_t reserveRowCount,
    float xgbThreshold)
{
    DatasetStats stats;
    ProcessedDataset dataset;
    DatasetSplit split;

    std::ifstream file(filePath);
    if (!file.is_open()) {
        std::cerr << "Could not open " << filePath << "\n";
        return false;
    }

    std::string line;
    std::getline(file, line); // Skip header

    dataset.labels.reserve(reserveRowCount);
    dataset.features.reserve(reserveRowCount * featureCount);

    while (std::getline(file, line)) {
        if (!DataPreprocessor::processRow(line, datasetType, dataset)) {
            std::cerr << "Invalid row found in " << filePath << "\n";
            return false;
        }
        ++stats.totalRows;
        if (dataset.labels.back() == 0) ++stats.normalCount;
        else if (dataset.labels.back() == 1) ++stats.fraudCount;
    }

    DataReporter::printStats(datasetName, stats);
    std::cout << "\n";

    if (!DatasetSplitter::stratifiedSplit(dataset.labels, TRAIN_RATIO, VALIDATION_RATIO, split)) {
        std::cerr << datasetName << " split failed.\n";
        return false;
    }

    // ---- RANDOM FOREST ----
    RandomForest randomForest;
    if (!randomForest.train(dataset, split.trainIndices)) {
        std::cerr << "Random Forest training failed for " << datasetName << "\n";
        return false;
    }

    std::vector<std::uint8_t> rfPredictions;
    if (!randomForest.predict(dataset, split.testIndices, rfPredictions)) {
        std::cerr << "Random Forest prediction failed for " << datasetName << "\n";
        return false;
    }

    ClassificationMetrics rfMetrics;
    if (!Metrics::calculate(dataset.labels, split.testIndices, rfPredictions, rfMetrics)) {
        std::cerr << "Metrics calculation failed for " << datasetName << "\n";
        return false;
    }

    DataReporter::printMetrics("RANDOM FOREST - " + datasetName, rfMetrics);

    // ---- XGBOOST ----
    XGBoost xgboost;
    if (!xgboost.train(dataset, split.trainIndices)) {
        std::cerr << "XGBoost training failed for " << datasetName << "\n";
        return false;
    }

    std::vector<std::uint8_t> xgbPredictions = xgboost.predict(dataset, split.testIndices, xgbThreshold);

    ClassificationMetrics xgbMetrics;
    if (!Metrics::calculate(dataset.labels, split.testIndices, xgbPredictions, xgbMetrics)) {
        std::cerr << "Metrics calculation failed for " << datasetName << "\n";
        return false;
    }

    DataReporter::printMetrics("XGBOOST - " + datasetName, xgbMetrics);

    return true;
}