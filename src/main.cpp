#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdint>

#include "DataLoader.h"
#include "DataReporter.h"
#include "DataPreprocessor.h"
#include "DatasetSplitter.h"
#include "Metrics.h"
#include "RandomForest.h"

struct DatasetConfig {
    const char* filePath;
    const char* targetColumn;
    const char* label;
};

int main() {
    std::cout << "Fraud Detection System\n\n";

    // Existing dataset statistics/reporting flow.
    constexpr DatasetConfig datasets[] = {
        { "Datas/BalancedData.csv",   "Class",   "Balanced Dataset"   },
        { "Datas/ImbalancedData.csv", "isFraud", "Imbalanced Dataset" },
    };

    for (const auto& datasetConfig : datasets) {
        DataLoader loader(datasetConfig.filePath, datasetConfig.targetColumn);
        const DatasetStats stats = loader.getDatasetStats();
        DataReporter::printStats(datasetConfig.label, stats);
        std::cout << '\n';
    }

    // -------------------- Balanced / CreditCard dataset --------------------
    {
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
        }

        if (!DatasetSplitter::stratifiedSplit(dataset.labels, 0.8, 0.1, split)){
            std::cerr << "Balanced dataset split failed.\n";
            return 1;
        }

        // Random Forest training / prediction / Metrics will go here.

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

        std::cout <<"Random Forest trained and predictions made for Balanced dataset.\n";
        std::cout <<"True Positives: " << metrics.truePositive << "\n";
        std::cout <<"True Negatives: " << metrics.trueNegative << "\n";
        std::cout <<"False Positives: " << metrics.falsePositive << "\n";
        std::cout <<"False Negatives: " << metrics.falseNegative << "\n";
        std::cout <<"Accuracy: " << metrics.accuracy * 100 << "%\n";
        std::cout <<"Precision: " << metrics.precision * 100 << "%\n";
        std::cout <<"Recall: " << metrics.recall * 100 << "%\n";
        std::cout <<"F1 Score: " << metrics.f1Score * 100 << "%\n\n";
    }

    // -------------------- Imbalanced / PaySim dataset --------------------
    {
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
        }

        if (!DatasetSplitter::stratifiedSplit(dataset.labels, 0.8, 0.1, split)){
            std::cerr << "Imbalanced dataset split failed.\n";
            return 1;
        }

        // Random Forest training / prediction / Metrics will go here.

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

        std::cout <<"Random Forest trained and predictions made for Imbalanced dataset.\n";
        std::cout <<"True Positives: " << metrics.truePositive << "\n";
        std::cout <<"True Negatives: " << metrics.trueNegative << "\n";
        std::cout <<"False Positives: " << metrics.falsePositive << "\n";
        std::cout <<"False Negatives: " << metrics.falseNegative << "\n";
        std::cout <<"Accuracy: " << metrics.accuracy *100 << "%\n";
        std::cout <<"Precision: " << metrics.precision * 100 << "%\n";
        std::cout <<"Recall: " << metrics.recall * 100 << "%\n";
        std::cout <<"F1 Score: " << metrics.f1Score * 100 << "%\n";
    }
    return 0;
}
