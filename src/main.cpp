#include <iostream>

#include "Config.h"
#include "Pipeline.h"
#include "DataPreprocessor.h"

int main() {

    std::cout << "\nFRAUD DETECTION SYSTEM\n\n";

    if (!Pipeline::run(BALANCED_DATA_PATH, "BalancedData.csv", DatasetType::CreditCard,
                        CREDIT_CARD_FEATURE_COUNT, BALANCED_ROW_COUNT, XGB_THRESHOLD_BALANCED)) {
        return 1;
    }

    if (!Pipeline::run(IMBALANCED_DATA_PATH, "ImbalancedData.csv", DatasetType::PaySim,
                        PAYSIM_FEATURE_COUNT, IMBALANCED_ROW_COUNT, XGB_THRESHOLD_IMBALANCED)) {
        return 1;
    }

    return 0;
}