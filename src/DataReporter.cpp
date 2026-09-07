#include "DataReporter.h"

#include <iomanip>
#include <iostream>

void DataReporter::printStats(const std::string_view datasetName, const DatasetStats &datasetStats) {
    std::cout << "=== " << datasetName << " ===\n";
    std::cout << "Dataset Statistics\n";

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
