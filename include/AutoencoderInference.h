#pragma once

#include "Autoencoder.h"

#include <cstdint>
#include <vector>

std::vector<float> calculateReconstructionErrors(const AnomalyModel& autoencoder, const torch::Tensor& inputTensor, int64_t batchSize);
torch::Tensor calculateFeatureErrors(const AnomalyModel& autoencoder, const torch::Tensor& inputTensor, int64_t batchSize);
std::vector<float> calculateWeightedScores(const torch::Tensor& featureErrors, const torch::Tensor& featureScale);

