#include <iostream>
#include <exception>
#include <filesystem>

#include "Config.h"
#include "Pipeline.h"
#include "DataPreprocessor.h"

int main() {
    std::cout << "\nFRAUD DETECTION SYSTEM\n\n";

    try {

        std::filesystem::create_directories(MODELS_DIRECTORY);
        std::filesystem::create_directories(RESULTS_DIRECTORY);
        if (!Pipeline::run(BALANCED_DATA_PATH, "BalancedData.csv", DatasetType::CreditCard, CREDIT_CARD_FEATURE_COUNT, BALANCED_ROW_COUNT, XGB_THRESHOLD_BALANCED))
            return 1;

        if (!Pipeline::run(IMBALANCED_DATA_PATH, "ImbalancedData.csv", DatasetType::PaySim, PAYSIM_FEATURE_COUNT, IMBALANCED_ROW_COUNT, XGB_THRESHOLD_IMBALANCED))
            return 1;
            
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}