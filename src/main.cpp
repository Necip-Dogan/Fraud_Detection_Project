#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>
#include <chrono>
#include <iomanip>

#include "DataLoader.h"
#include "DataReporter.h"
#include "DataPreprocessor.h"
#include "DatasetSplitter.h"
#include "Metrics.h"
#include "RandomForest.h"
#include "XGboost.h"

int main() {

    std::cout << "\nFRAUD DETECTION SYSTEM\n\n";

    // -------------------- Balanced / CreditCard dataset --------------------
    {
        DatasetStats stats;
        ProcessedDataset dataset;
        DatasetSplit split;

        std::ifstream file("Datas/BalancedData.csv");

        if (!file.is_open()) {
            std::cerr << "Could not open BalancedData.csv\n";
            return 1;
        }

        std::string line;
        std::getline(file, line); // Skip header

        while (std::getline(file, line)) {
            if (!DataPreprocessor::processRow(line, DatasetType::CreditCard, dataset)){
                std::cerr << "Invalid row found in BalancedData.csv\n";
                return 1;
            }

            ++stats.totalRows;
            if (dataset.labels.back() == 0) {
                ++stats.normalCount;
            } else if (dataset.labels.back() == 1) {
                ++stats.fraudCount;
            }
        }

        DataReporter::printStats("BalancedData.csv", stats);
        std::cout << "\n";

        if (!DatasetSplitter::stratifiedSplit(dataset.labels, 0.8, 0.1, split)){
            std::cerr << "Balanced dataset split failed.\n";
            return 1;
        }

        // RANDOM FOREST
/*
        RandomForest randomForest;

        if(!randomForest.train(dataset, split)){
            std::cerr << "Random Forest training failed for Balanced dataset.\n";
            return 1;
        }

        std::vector<std::uint8_t> predictions;
        if(!randomForest.predict(dataset, split.testIndices, predictions)){
            std::cerr << "Random Forest prediction failed for Balanced dataset.\n";
            return 1;
        }

        ClassificationMetrics metrics;
        if(!Metrics::calculate(dataset.labels, split.testIndices, predictions, metrics)){
            std::cerr << "Metrics calculation failed for Balanced dataset.\n";
            return 1;
        }

        std::cout <<"True Positives: " << metrics.truePositive << "\n";
        std::cout <<"True Negatives: " << metrics.trueNegative << "\n";
        std::cout <<"False Positives: " << metrics.falsePositive << "\n";
        std::cout <<"False Negatives: " << metrics.falseNegative << "\n\n";

        std::cout <<"Accuracy: " << metrics.accuracy * 100 << "%\n";
        std::cout <<"Precision: " << metrics.precision * 100 << "%\n";
        std::cout <<"Recall: " << metrics.recall * 100 << "%\n";
        std::cout <<"F1 Score: " << metrics.f1Score * 100 << "%\n\n"; */

        // XGBOOST

        XGBoost xgboost;

        std::cout << "\n========== XGBOOST BALANCED TIMING ==========\n";
        auto tPipelineStart_bal = std::chrono::steady_clock::now();

        if (!xgboost.train(dataset, split.trainIndices))
        {
            std::cerr << "XGBoost training failed for Balanced dataset.\n";
            return 1;
        }

        std::vector<std::uint8_t> predictions =
            xgboost.predict(dataset, split.testIndices);

        ClassificationMetrics metrics;

        auto tMetricsStart_bal = std::chrono::steady_clock::now();

        if (!Metrics::calculate(
                dataset.labels,
                split.testIndices,
                predictions,
                metrics))
        {
            std::cerr << "Metrics calculation failed for Balanced dataset.\n";
            return 1;
        }

        auto tMetricsEnd_bal = std::chrono::steady_clock::now();
        auto tPipelineEnd_bal = std::chrono::steady_clock::now();

        std::cout << std::fixed << std::setprecision(6)
                  << "  Metrics calculation       : "
                  << std::chrono::duration<double>(tMetricsEnd_bal - tMetricsStart_bal).count() << " s\n";
        std::cout << "  Total XGBoost pipeline    : "
                  << std::chrono::duration<double>(tPipelineEnd_bal - tPipelineStart_bal).count() << " s\n";
        std::cout << "==============================================\n";

        std::cout << "\nXGBOOST - BALANCED DATASET\n\n";

        std::cout << "True Positives: " << metrics.truePositive << "\n";
        std::cout << "True Negatives: " << metrics.trueNegative << "\n";
        std::cout << "False Positives: " << metrics.falsePositive << "\n";
        std::cout << "False Negatives: " << metrics.falseNegative << "\n\n";

        std::cout << "Accuracy: " << metrics.accuracy * 100 << "%\n";
        std::cout << "Precision: " << metrics.precision * 100 << "%\n";
        std::cout << "Recall: " << metrics.recall * 100 << "%\n";
        std::cout << "F1 Score: " << metrics.f1Score * 100 << "%\n\n";
    }

    // -------------------- Imbalanced / PaySim dataset --------------------
    {
        DatasetStats stats;
        ProcessedDataset dataset;
        DatasetSplit split;

        std::ifstream file("Datas/ImbalancedData.csv");

        if (!file.is_open()) {
            std::cerr << "Could not open ImbalancedData.csv\n";
            return 1;
        }

        std::string line;
        std::getline(file, line); // Skip header

        while (std::getline(file, line)) {
            if (!DataPreprocessor::processRow(line, DatasetType::PaySim, dataset)){
                std::cerr << "Invalid row found in ImbalancedData.csv\n";
                return 1;
            }

            ++stats.totalRows;
            if (dataset.labels.back() == 0) {
                ++stats.normalCount;
            } else if (dataset.labels.back() == 1) {
                ++stats.fraudCount;
            }
        }

        DataReporter::printStats("ImbalancedData.csv", stats);
        std::cout << "\n";

        if (!DatasetSplitter::stratifiedSplit(dataset.labels, 0.8, 0.1, split)){
            std::cerr << "Imbalanced dataset split failed.\n";
            return 1;
        }

        // RANDOM FOREST
/*
        RandomForest randomForest;

        if(!randomForest.train(dataset, split)){
            std::cerr << "Random Forest training failed for Imbalanced dataset.\n";
            return 1;
        }

        std::vector<std::uint8_t> predictions;
        if(!randomForest.predict(dataset, split.testIndices, predictions)){
            std::cerr << "Random Forest prediction failed for Imbalanced dataset.\n";
            return 1;
        }

        ClassificationMetrics metrics;
        if(!Metrics::calculate(dataset.labels, split.testIndices, predictions, metrics)){
            std::cerr << "Metrics calculation failed for Imbalanced dataset.\n";
            return 1;
        }

        std::cout <<"True Positives: " << metrics.truePositive << "\n";
        std::cout <<"True Negatives: " << metrics.trueNegative << "\n";
        std::cout <<"False Positives: " << metrics.falsePositive << "\n";
        std::cout <<"False Negatives: " << metrics.falseNegative << "\n\n";
        
        std::cout <<"Accuracy: " << metrics.accuracy *100 << "%\n";
        std::cout <<"Precision: " << metrics.precision * 100 << "%\n";
        std::cout <<"Recall: " << metrics.recall * 100 << "%\n";
        std::cout <<"F1 Score: " << metrics.f1Score * 100 << "%\n"; */

        // XGBOOST

        XGBoost xgboost;

        std::cout << "\n========== XGBOOST IMBALANCED TIMING ==========\n";
        auto tPipelineStart_imb = std::chrono::steady_clock::now();

        if (!xgboost.train(dataset, split.trainIndices))
        {
            std::cerr << "XGBoost training failed for Imbalanced dataset.\n";
            return 1;
        }

        std::vector<std::uint8_t> predictions =
            xgboost.predict(dataset, split.testIndices, 0.39f);

        ClassificationMetrics metrics;

        auto tMetricsStart_imb = std::chrono::steady_clock::now();

        if (!Metrics::calculate(
                dataset.labels,
                split.testIndices,
                predictions,
                metrics))
        {
            std::cerr << "Metrics calculation failed for Imbalanced dataset.\n";
            return 1;
        }

        auto tMetricsEnd_imb = std::chrono::steady_clock::now();
        auto tPipelineEnd_imb = std::chrono::steady_clock::now();

        std::cout << std::fixed << std::setprecision(6)
                  << "  Metrics calculation       : "
                  << std::chrono::duration<double>(tMetricsEnd_imb - tMetricsStart_imb).count() << " s\n";
        std::cout << "  Total XGBoost pipeline    : "
                  << std::chrono::duration<double>(tPipelineEnd_imb - tPipelineStart_imb).count() << " s\n";
        std::cout << "================================================\n";

        std::cout << "\nXGBOOST - IMBALANCED DATASET\n\n";

        std::cout << "True Positives: " << metrics.truePositive << "\n";
        std::cout << "True Negatives: " << metrics.trueNegative << "\n";
        std::cout << "False Positives: " << metrics.falsePositive << "\n";
        std::cout << "False Negatives: " << metrics.falseNegative << "\n\n";

        std::cout << "Accuracy: " << metrics.accuracy * 100 << "%\n";
        std::cout << "Precision: " << metrics.precision * 100 << "%\n";
        std::cout << "Recall: " << metrics.recall * 100 << "%\n";
        std::cout << "F1 Score: " << metrics.f1Score * 100 << "%\n\n";
    }

    return 0;
}
