#include "DataReporter.h"

#include <iomanip>
#include <iostream>

void DataReporter::printStats(const std::string_view datasetName, const DatasetStats &datasetStats) {
    std::cout << "=== " << datasetName << " ===\n\n";

    std::cout << "Total Rows : " <<datasetStats.totalRows << "\n";
    std::cout << "Normal Transactions : " << datasetStats.normalCount << "\n";
    std::cout << "Fraudulent Transactions : " << datasetStats.fraudCount << "\n";

    if (datasetStats.totalRows == 0) return;

    const double fraudPercentage = static_cast<double>(datasetStats.fraudCount) / static_cast<double>(datasetStats.totalRows) * 100.0;
    const double normalPercentage = static_cast<double>(datasetStats.normalCount) / static_cast<double>(datasetStats.totalRows) * 100.0;
    
    std::cout << std::fixed << std::setprecision(4);

    std::cout << "Fraud Percentage : " << fraudPercentage << "%\n";
    std::cout << "Normal Percentage : " << normalPercentage << "%\n";

}

void DataReporter::printMetrics(const std::string_view label, const ClassificationMetrics& metrics) {
    std::cout << "=== " << label << " ===\n\n";
    std::cout << "True Positives: " << metrics.truePositive << "\n";
    std::cout << "True Negatives: " << metrics.trueNegative << "\n";
    std::cout << "False Positives: " << metrics.falsePositive << "\n";
    std::cout << "False Negatives: " << metrics.falseNegative << "\n\n";

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "Accuracy: " << metrics.accuracy * 100 << "%\n";
    std::cout << "Precision: " << metrics.precision * 100 << "%\n";
    std::cout << "Recall: " << metrics.recall * 100 << "%\n";
    std::cout << "F1 Score: " << metrics.f1Score * 100 << "%\n\n";
}

void DataReporter::printRankingMetrics(const RankingResult &rankingResult) {

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "ROC-AUC: " << rankingResult.rocAuc << "\n";
    std::cout << "PR-AUC: " << rankingResult.prAuc << "\n";
    std::cout << "Best F1 Threshold: " << rankingResult.bestThreshold << "\n";

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "Best F1: " << rankingResult.bestF1 * 100 << "%\n\n";
}
