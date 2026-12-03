#include "ResultWriter.h"

#include <fstream>
#include <iomanip>


// ----- RANKING CURVES -----
// Writes <filePrefix>_pr.csv (recall, precision) and <filePrefix>_roc.csv (fpr, tpr).

bool ResultWriter::writeRankingCurves(const RankingResult& rankingResult, const std::string& filePrefix) {
    std::ofstream prFile(filePrefix + "_pr.csv");
    std::ofstream rocFile(filePrefix + "_roc.csv");
    if (!prFile.is_open() || !rocFile.is_open())
        return false;

    prFile << std::setprecision(8) << "recall,precision\n";
    for (const CurvePoint& point : rankingResult.prCurve)
        prFile << point.x << "," << point.y << "\n";

    rocFile << std::setprecision(8) << "fpr,tpr\n";
    for (const CurvePoint& point : rankingResult.rocCurve)
        rocFile << point.x << "," << point.y << "\n";

    return prFile.good() && rocFile.good();
}


// ----- AUTOENCODER TRAINING HISTORY -----
// One row per epoch.

bool ResultWriter::writeAutoencoderHistory(const TrainingResult& trainingResult, const std::string& filePath) {
    std::ofstream file(filePath);
    if (!file.is_open())
        return false;

    file << std::setprecision(8) << "epoch,training_loss,validation_loss,validation_pr_auc,validation_roc_auc\n";
    for (const EpochLoss& epochLoss : trainingResult.epochLoss)
        file << epochLoss.epoch << "," << epochLoss.trainingLoss << "," << epochLoss.validationLoss << ","
             << epochLoss.validationPrAuc << "," << epochLoss.validationRocAuc << "\n";

    return file.good();
}


// ----- GRU CLASSIFIER TRAINING HISTORY -----
// One row per epoch.

bool ResultWriter::writeClassifierHistory(const ClassifierTrainingResult& classifierTrainingResult, const std::string& filePath) {
    std::ofstream file(filePath);
    if (!file.is_open())
        return false;

    file << std::setprecision(8) << "epoch,training_loss,validation_pr_auc,validation_roc_auc\n";
    for (const ClassifierEpoch& classifierEpoch : classifierTrainingResult.classifierEpochs)
        file << classifierEpoch.epoch << "," << classifierEpoch.trainingLoss << ","
             << classifierEpoch.validationPrAuc << "," << classifierEpoch.validationRocAuc << "\n";

    return file.good();
}