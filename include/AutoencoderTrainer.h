#pragma once

#include "Autoencoder.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct EpochLoss {
    int epoch = 0;
    double trainingLoss = 0.0;
    double validationLoss = 0.0;
    double validationPrAuc = 0.0;
    double validationRocAuc = 0.0;
};

struct TrainingResult {
    std::vector<EpochLoss> epochLoss;
    int bestEpoch = 0;
    double bestValidationPrAuc = 0.0;
};

TrainingResult trainAutoencoder(
    const AnomalyModel& autoencoder,
    const torch::Tensor& trainingTensor,
    const torch::Tensor& validationTensor,
    const std::vector<std::uint8_t>& labels,
    const std::vector<std::size_t>& validationIndices,
    int epochs,
    int64_t batchSize,
    double learningRate,
    const std::string& modelPath
);