#pragma once

#include <cstddef>
#include <cstdint>

// ---- Dataset paths ----
inline constexpr const char* BALANCED_DATA_PATH = "Datas/BalancedData.csv";
inline constexpr const char* IMBALANCED_DATA_PATH = "Datas/ImbalancedData.csv";

// ---- Feature counts ----
inline constexpr std::size_t CREDIT_CARD_FEATURE_COUNT = 29;
inline constexpr std::size_t PAYSIM_FEATURE_COUNT = 11;

// ---- Reserve sizes ----
inline constexpr std::size_t BALANCED_ROW_COUNT = 568630;
inline constexpr std::size_t IMBALANCED_ROW_COUNT = 6362620;

// ---- Split ----
inline constexpr double TRAIN_RATIO = 0.8;
inline constexpr double VALIDATION_RATIO = 0.1;
inline constexpr std::uint32_t SEED = 42;

// ---- Random Forest ----
inline constexpr int RF_TREE_COUNT = 5;
inline constexpr int RF_MAX_DEPTH = 20;
inline constexpr int RF_MIN_SAMPLE_COUNT = 2;
inline constexpr int RF_ACTIVE_VAR_COUNT = 8;
inline constexpr float RF_NORMAL_PRIOR = 1.0f;
inline constexpr float RF_FRAUD_PRIOR = 3.0f;
inline constexpr double RF_TERM_EPSILON = 0.01;
inline constexpr float RF_FRAUD_THRESHOLD = 0.30f;

// ---- XGBoost ----
inline constexpr int XGB_MAX_DEPTH = 6;
inline constexpr double XGB_ETA = 0.3;
inline constexpr double XGB_SCALE_POS_WEIGHT = 1.6;
inline constexpr int XGB_NUM_BOOST_ROUND = 100;
inline constexpr float XGB_THRESHOLD_BALANCED = 0.5f;
inline constexpr float XGB_THRESHOLD_IMBALANCED = 0.39f;

