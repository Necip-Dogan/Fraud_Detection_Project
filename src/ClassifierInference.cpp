#include "ClassifierInference.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

// Validation: rank all validation rows by fraud score (logit; eval mode and no-grad inside).

// ----- CLASSIFIER SCORES CALCULATION -----
// How likely is each row to be fraud? (sigmoid probability)

std::vector<float> calculateClassifierScores(GruClassifier& gruClassifier, const torch::Tensor& inputTensor, int64_t batchSize) {

    if (batchSize <= 0 || inputTensor.dim() != 2 || inputTensor.size(1) != gruClassifier->inputSize || inputTensor.size(0) == 0)
        throw std::invalid_argument("Inference requires a nonempty [N, inputSize] tensor and positive batch size.");

    const torch::Device device = gruClassifier->parameters().front().device();
    gruClassifier->eval();
    torch::NoGradGuard noGrad;

    std::vector<float> scores;
    scores.reserve(static_cast<size_t>(inputTensor.size(0)));

    for (int64_t start = 0; start < inputTensor.size(0); start += batchSize) {

        const int64_t currentBatchSize = std::min(batchSize, inputTensor.size(0) - start);

        auto batch = inputTensor.narrow(0, start, currentBatchSize).to(device);

        // auto batchScores = torch::sigmoid(gruClassifier->forward(batch)).to(torch::kCPU).contiguous();
        auto batchScores = gruClassifier->forward(batch).to(torch::kCPU).contiguous();

        const float* values = batchScores.data_ptr<float>();

        for (int64_t i = 0; i < currentBatchSize; ++i) {
            if (!std::isfinite(values[i]))
                throw std::runtime_error("GRU classifier produced a non-finite score.");
            scores.push_back(values[i]);
        }
    }
    return scores;
}