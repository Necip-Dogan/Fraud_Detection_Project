#pragma once

#include "GruClassifier.h"

#include <cstdint>
#include <vector>

std::vector<float> calculateClassifierScores(GruClassifier& gruClassifier, const torch::Tensor& inputTensor, int64_t batchSize);
