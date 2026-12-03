#pragma once

#include "GruClassifier.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct ClassifierEpoch {
    int epoch = 0;
    double trainingLoss = 0.0;
    double validationPrAuc = 0.0;
    double validationRocAuc = 0.0;
};

struct ClassifierTrainingResult {
    std::vector<ClassifierEpoch> classifierEpochs;
    int bestEpoch = 0;
    double bestValidationPrAuc = 0.0;
};

ClassifierTrainingResult trainClassifier(
    GruClassifier& gruClassifier,
    const torch::Tensor& trainingTensor,
    const torch::Tensor& trainingLabels,
    const torch::Tensor& validationTensor,
    const std::vector<std::uint8_t>& labels,
    const std::vector<std::size_t>& validationIndices,
    int epochs,
    int64_t batchSize,
    double learningRate,
    double positiveWeight,
    const std::string& modelPath
);