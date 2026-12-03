#include "Pipeline.h"
#include "Config.h"
#include "DataReporter.h"
#include "DatasetSplitter.h"
#include "Metrics.h"
#include "RankingMetrics.h"
#include "RandomForest.h"
#include "XGBoost.h"
#include "FeatureScaler.h"
#include "AutoencoderTrainer.h"
#include "AutoencoderInference.h"
#include "ClassifierTrainer.h"
#include "ClassifierInference.h"
#include "ResultWriter.h"

#include <fstream>
#include <iostream>
#include <chrono>
#include <iomanip>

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

    // Prefix of the CSV files written for the report, e.g. "Results/paysim" -> "Results/paysim_gru_pr.csv".
    const std::string resultPrefix = std::string(RESULTS_DIRECTORY) + ((datasetType == DatasetType::PaySim) ? "/paysim" : "/balanced");

    // ---- RANDOM FOREST ----
    if constexpr (RUN_RF) {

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

        std::vector<float> rfScores;
        if (!randomForest.predictScores(dataset, split.testIndices, rfScores)) {
            std::cerr << "Random Forest scoring failed for " <<datasetName << "\n";
            return false;
        }

        RankingResult rfRankingResult;
        if (!RankingMetrics::calculate(dataset.labels, split.testIndices, rfScores, rfRankingResult)) {
            std::cerr << "Ranking metrics calculation failed for " << datasetName << "\n";
            return false;
        }

        DataReporter::printMetrics("RANDOM FOREST - " + datasetName, rfMetrics);
        DataReporter::printRankingMetrics(rfRankingResult);

        if (!ResultWriter::writeRankingCurves(rfRankingResult, resultPrefix + "_rf"))
            std::cerr << "Warning: RF curve CSVs could not be written for " << datasetName << "\n";

        // Extra row (Experiment 5): threshold chosen like AE/GRU, by the best F1 on the validation set.
        std::vector<float> rfValidationScores;
        if (!randomForest.predictScores(dataset, split.validationIndices, rfValidationScores)) {
            std::cerr << "Random Forest validation scoring failed for " << datasetName << "\n";
            return false;
        }

        RankingResult rfValidationRankingResult;
        if (!RankingMetrics::calculate(dataset.labels, split.validationIndices, rfValidationScores, rfValidationRankingResult)) {
            std::cerr << "RF validation ranking failed for " << datasetName << "\n";
            return false;
        }
        const float rfValidationThreshold = rfValidationRankingResult.bestThreshold;

        std::vector<std::uint8_t> rfValidationThresholdPredictions;
        ClassificationMetrics rfValidationThresholdMetrics;
        if (!RankingMetrics::applyThreshold(rfScores, rfValidationThreshold, rfValidationThresholdPredictions) ||
            !Metrics::calculate(dataset.labels, split.testIndices, rfValidationThresholdPredictions, rfValidationThresholdMetrics)) {
            std::cerr << "RF validation threshold evaluation failed for " << datasetName << "\n";
            return false;
        }

        std::cout << std::defaultfloat << std::setprecision(6);
        std::cout << "RF validation threshold: " << rfValidationThreshold << " (validation F1: " << rfValidationRankingResult.bestF1 * 100 << "%)\n\n";
        DataReporter::printMetrics("RANDOM FOREST (VALIDATION THRESHOLD) - " + datasetName, rfValidationThresholdMetrics);
    }

    // ---- XGBOOST ----
    if constexpr (RUN_XGB) {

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

        const std::vector<float> xgbScores = xgboost.predictScores(dataset, split.testIndices);

        RankingResult xgbRankingResult;
        if (!RankingMetrics::calculate(dataset.labels, split.testIndices, xgbScores, xgbRankingResult)) {
            std::cerr << "Ranking metrics calculation failed for " << datasetName << "\n";
            return false;
        }

        DataReporter::printMetrics("XGBOOST - " + datasetName, xgbMetrics);
        DataReporter::printRankingMetrics(xgbRankingResult);

        if (!ResultWriter::writeRankingCurves(xgbRankingResult, resultPrefix + "_xgb"))
            std::cerr << "Warning: XGB curve CSVs could not be written for " << datasetName << "\n";

        // Extra row (Experiment 5): threshold chosen like AE/GRU, by the best F1 on the validation set.
        const std::vector<float> xgbValidationScores = xgboost.predictScores(dataset, split.validationIndices);

        RankingResult xgbValidationRankingResult;
        if (!RankingMetrics::calculate(dataset.labels, split.validationIndices, xgbValidationScores, xgbValidationRankingResult)) {
            std::cerr << "XGB validation ranking failed for " << datasetName << "\n";
            return false;
        }
        const float xgbValidationThreshold = xgbValidationRankingResult.bestThreshold;

        std::vector<std::uint8_t> xgbValidationThresholdPredictions;
        ClassificationMetrics xgbValidationThresholdMetrics;
        if (!RankingMetrics::applyThreshold(xgbScores, xgbValidationThreshold, xgbValidationThresholdPredictions) ||
            !Metrics::calculate(dataset.labels, split.testIndices, xgbValidationThresholdPredictions, xgbValidationThresholdMetrics)) {
            std::cerr << "XGB validation threshold evaluation failed for " << datasetName << "\n";
            return false;
        }

        std::cout << std::defaultfloat << std::setprecision(6);
        std::cout << "XGB validation threshold: " << xgbValidationThreshold << " (validation F1: " << xgbValidationRankingResult.bestF1 * 100 << "%)\n\n";
        DataReporter::printMetrics("XGBOOST (VALIDATION THRESHOLD) - " + datasetName, xgbValidationThresholdMetrics);

    }

    // ---- FEATURE SCALING (AE / GRU) ----
    FeatureScaler featureScaler;
    torch::Tensor validationTensor;
    torch::Tensor testTensor;
    if constexpr (RUN_AE || RUN_GRU) {
        if (!featureScaler.fit(dataset, split.trainIndices)) {
            std::cerr << "Feature scaler fit failed for " << datasetName << "\n";
            return false;
        }

        validationTensor = featureScaler.toTensor(dataset, split.validationIndices);
        testTensor = featureScaler.toTensor(dataset, split.testIndices);
    }

    // ---- AUTOENCODER ----
    if constexpr (RUN_AE) {

        std::vector<std::size_t> trainNormalIndices;
        std::vector<std::size_t> validationNormalIndices;

        if (!filterIndicesByLabel(dataset.labels, split.trainIndices, 0, trainNormalIndices) || !filterIndicesByLabel(dataset.labels, split.validationIndices, 0, validationNormalIndices)) {
            std::cerr << "Normal index filtering failed for " << datasetName << "\n";
            return false;
        }

        std::cout << "AE train (normal): " << trainNormalIndices.size() << ", validation (normal): " << validationNormalIndices.size() << "\n";



        const std::int64_t aeLatent = (datasetType == DatasetType::PaySim) ? AE_LATENT_PAYSIM : AE_LATENT_BALANCED;
        const int aeEpochs = (datasetType == DatasetType::PaySim) ? AE_EPOCHS_PAYSIM : AE_EPOCHS_BALANCED;
        const std::string aeModelPath = std::string(MODELS_DIRECTORY) + ((datasetType == DatasetType::PaySim) ? "/ae_paysim.pt" : "/ae_balanced.pt");

        const torch::Tensor aeTrainTensor = featureScaler.toTensor(dataset, trainNormalIndices);
        const torch::Tensor aeValidationTensor = featureScaler.toTensor(dataset, validationNormalIndices);

        torch::manual_seed(SEED);
        AnomalyModel autoencoder = std::make_shared<AutoencoderImpl>(static_cast<std::int64_t>(dataset.featureCount), AE_HIDDEN1, AE_HIDDEN2, aeLatent);

        std::cout << std::defaultfloat << std::setprecision(6);

        std::int64_t parameterCount = 0;
        for (const torch::Tensor& parameter : autoencoder->parameters())
            parameterCount += parameter.numel();

        std::cout << "AE layers: " << dataset.featureCount << "-" << AE_HIDDEN1 << "-" << AE_HIDDEN2 << "-" << aeLatent << " | Parameters: " << parameterCount << "\n";

        const auto aeTrainStart = std::chrono::steady_clock::now();
        const TrainingResult aeTrainingResult = trainAutoencoder(autoencoder, aeTrainTensor, validationTensor, dataset.labels, split.validationIndices, aeEpochs, AE_BATCH_SIZE, AE_LEARNING_RATE, aeModelPath);
        if (torch::cuda::is_available())
            torch::cuda::synchronize();
        const double aeTrainSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - aeTrainStart).count();

        std::cout << "AE best epoch: " << aeTrainingResult.bestEpoch << " | Best validation PR-AUC: " << aeTrainingResult.bestValidationPrAuc
                  << " | Training time: " << aeTrainSeconds << " s (" << aeTrainSeconds / aeEpochs << " s/epoch)\n";

        const torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
        torch::load(autoencoder, aeModelPath, device);
        autoencoder->to(device);

                const std::vector<float> aeValidationScores = calculateReconstructionErrors(autoencoder, validationTensor, AE_BATCH_SIZE);

        RankingResult aeValidationRankingResult;
        if (!RankingMetrics::calculate(dataset.labels, split.validationIndices, aeValidationScores, aeValidationRankingResult)) {
            std::cerr << "AE validation ranking failed for " << datasetName << "\n";
            return false;
        }
        const float aeThreshold = aeValidationRankingResult.bestThreshold;

        const std::vector<float> aeValidationNormalScores = calculateReconstructionErrors(autoencoder, aeValidationTensor, AE_BATCH_SIZE);

        float aePercentileThreshold = 0.0f;
        if (!RankingMetrics::percentileThreshold(aeValidationNormalScores, AE_PERCENTILE, aePercentileThreshold)) {
            std::cerr << "AE percentile threshold failed for " << datasetName << "\n";
            return false;
        }

        std::cout << "AE validation PR-AUC: " << aeValidationRankingResult.prAuc << " | ROC-AUC: " << aeValidationRankingResult.rocAuc
                  << " | Best F1: " << aeValidationRankingResult.bestF1 * 100 << "% at threshold " << aeThreshold << "\n";
        std::cout << "AE percentile threshold (" << AE_PERCENTILE << "): " << aePercentileThreshold << "\n";

        const auto aeTestStart = std::chrono::steady_clock::now();
        const std::vector<float> aeTestScores = calculateReconstructionErrors(autoencoder, testTensor, AE_BATCH_SIZE);
        if (torch::cuda::is_available())
            torch::cuda::synchronize();
        const double aeTestSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - aeTestStart).count();
        std::cout << "AE test scoring time: " << aeTestSeconds << " s\n\n";

        std::vector<std::uint8_t> aePredictions;
        std::vector<std::uint8_t> aePercentilePredictions;
        if (!RankingMetrics::applyThreshold(aeTestScores, aeThreshold, aePredictions) ||
            !RankingMetrics::applyThreshold(aeTestScores, aePercentileThreshold, aePercentilePredictions)) {
            std::cerr << "AE thresholding failed for " << datasetName << "\n";
            return false;
        }

        ClassificationMetrics aeMetrics;
        ClassificationMetrics aePercentileMetrics;
        if (!Metrics::calculate(dataset.labels, split.testIndices, aePredictions, aeMetrics) ||
            !Metrics::calculate(dataset.labels, split.testIndices, aePercentilePredictions, aePercentileMetrics)) {
            std::cerr << "Metrics calculation failed for " << datasetName << "\n";
            return false;
        }

        RankingResult aeRankingResult;
        if (!RankingMetrics::calculate(dataset.labels, split.testIndices, aeTestScores, aeRankingResult)) {
            std::cerr << "Ranking metrics calculation failed for " << datasetName << "\n";
            return false;
        }

        DataReporter::printMetrics("AUTOENCODER - " + datasetName, aeMetrics);
        DataReporter::printRankingMetrics(aeRankingResult);
        DataReporter::printMetrics("AUTOENCODER (PERCENTILE THRESHOLD) - " + datasetName, aePercentileMetrics);

        if (!ResultWriter::writeRankingCurves(aeRankingResult, resultPrefix + "_ae") ||
            !ResultWriter::writeAutoencoderHistory(aeTrainingResult, resultPrefix + "_ae_history.csv"))
            std::cerr << "Warning: AE CSVs could not be written for " << datasetName << "\n";
    }

        // ---- GRU CLASSIFIER ----
    if constexpr (RUN_GRU) {

        const int gruEpochs = (datasetType == DatasetType::PaySim) ? GRU_EPOCHS_PAYSIM : GRU_EPOCHS_BALANCED;
        const double gruPositiveWeight = (datasetType == DatasetType::PaySim) ? GRU_POSITIVE_WEIGHT_PAYSIM : GRU_POSITIVE_WEIGHT_BALANCED;
        // Pipeline.cpp, GRU block (next to gruPositiveWeight)
        const double gruLearningRate = (datasetType == DatasetType::PaySim) ? GRU_LEARNING_RATE_PAYSIM : GRU_LEARNING_RATE_BALANCED;
        const std::string gruModelPath = std::string(MODELS_DIRECTORY) + ((datasetType == DatasetType::PaySim) ? "/gru_paysim.pt" : "/gru_balanced.pt");

        const torch::Tensor gruTrainTensor = featureScaler.toTensor(dataset, split.trainIndices);
        const torch::Tensor gruTrainLabels = FeatureScaler::labelsToTensor(dataset, split.trainIndices);

        torch::manual_seed(SEED);
        GruClassifier gruClassifier(static_cast<std::int64_t>(dataset.featureCount), GRU_HIDDEN_SIZE, GRU_HEAD_SIZE);

        std::cout << std::defaultfloat << std::setprecision(6);

        std::int64_t parameterCount = 0;
        for (const torch::Tensor& parameter : gruClassifier->parameters())
            parameterCount += parameter.numel();

        std::cout << "GRU train rows: " << gruTrainTensor.size(0) << " | Hidden: " << GRU_HIDDEN_SIZE << ", Head: " << GRU_HEAD_SIZE
                  << " | Parameters: " << parameterCount << " | lr: " << gruLearningRate << " | pos_weight: " << gruPositiveWeight << "\n";

        const auto gruTrainStart = std::chrono::steady_clock::now();
        const ClassifierTrainingResult gruTrainingResult = trainClassifier(gruClassifier, gruTrainTensor, gruTrainLabels, validationTensor, dataset.labels, split.validationIndices, gruEpochs, GRU_BATCH_SIZE, gruLearningRate, gruPositiveWeight, gruModelPath);
        if (torch::cuda::is_available())
            torch::cuda::synchronize();
        const double gruTrainSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - gruTrainStart).count();

        std::cout << "GRU best epoch: " << gruTrainingResult.bestEpoch << " | Best validation PR-AUC: " << gruTrainingResult.bestValidationPrAuc
                  << " | Training time: " << gruTrainSeconds << " s (" << gruTrainSeconds / gruEpochs << " s/epoch)\n";

        const torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
        torch::load(gruClassifier, gruModelPath, device);
        gruClassifier->to(device);

        const std::vector<float> gruValidationScores = calculateClassifierScores(gruClassifier, validationTensor, GRU_BATCH_SIZE);

        RankingResult gruValidationRankingResult;
        if (!RankingMetrics::calculate(dataset.labels, split.validationIndices, gruValidationScores, gruValidationRankingResult)) {
            std::cerr << "GRU validation ranking failed for " << datasetName << "\n";
            return false;
        }
        const float gruThreshold = gruValidationRankingResult.bestThreshold;

        std::cout << "GRU validation PR-AUC: " << gruValidationRankingResult.prAuc << " | ROC-AUC: " << gruValidationRankingResult.rocAuc
                  << " | Best F1: " << gruValidationRankingResult.bestF1 * 100 << "% at threshold " << gruThreshold << "\n";

        const auto gruTestStart = std::chrono::steady_clock::now();
        const std::vector<float> gruTestScores = calculateClassifierScores(gruClassifier, testTensor, GRU_BATCH_SIZE);
        if (torch::cuda::is_available())
            torch::cuda::synchronize();
        const double gruTestSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - gruTestStart).count();

        std::cout << "GRU test scoring time: " << gruTestSeconds << " s\n\n";

        std::vector<std::uint8_t> gruPredictions;
        if (!RankingMetrics::applyThreshold(gruTestScores, gruThreshold, gruPredictions)) {
            std::cerr << "GRU thresholding failed for " << datasetName << "\n";
            return false;
        }

        ClassificationMetrics gruMetrics;
        if (!Metrics::calculate(dataset.labels, split.testIndices, gruPredictions, gruMetrics)) {
            std::cerr << "Metrics calculation failed for " << datasetName << "\n";
            return false;
        }

        RankingResult gruRankingResult;
        if (!RankingMetrics::calculate(dataset.labels, split.testIndices, gruTestScores, gruRankingResult)) {
            std::cerr << "Ranking metrics calculation failed for " << datasetName << "\n";
            return false;
        }

        DataReporter::printMetrics("GRU CLASSIFIER - " + datasetName, gruMetrics);
        DataReporter::printRankingMetrics(gruRankingResult);

        if (!ResultWriter::writeRankingCurves(gruRankingResult, resultPrefix + "_gru") ||
            !ResultWriter::writeClassifierHistory(gruTrainingResult, resultPrefix + "_gru_history.csv"))
            std::cerr << "Warning: GRU CSVs could not be written for " << datasetName << "\n";
    }

    return true;
}

bool Pipeline::filterIndicesByLabel(const std::vector<std::uint8_t> &labels, const std::vector<std::size_t> &indices, std::uint8_t label, std::vector<std::size_t> &filteredIndices) {
    filteredIndices.clear();

    for (const std::size_t datasetIndex : indices) {
        if (datasetIndex >= labels.size())
            return false;
        if (labels[datasetIndex] == label)
            filteredIndices.push_back(datasetIndex);
    }

    return !filteredIndices.empty();
}