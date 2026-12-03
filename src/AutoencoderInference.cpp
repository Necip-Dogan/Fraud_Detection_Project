#include "AutoencoderInference.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>


// ----- RECONSTRUCTION ERRORS CALCULATION -----
// How much the flows are anormal?

std::vector<float> calculateReconstructionErrors(const AnomalyModel& autoencoder, const torch::Tensor& inputTensor, int64_t batchSize) {

    if (batchSize <= 0 || inputTensor.dim() != 2 || inputTensor.size(1) != autoencoder -> inputSize || inputTensor.size(0) == 0)
        throw std::invalid_argument("Inference requires a nonempty [N, inputSize] tensor and positive batch size.");

    const torch::Device device = autoencoder->parameters().front().device();
    autoencoder -> eval();
    torch::NoGradGuard noGrad;

    std::vector<float> errors;
    errors.reserve(static_cast<size_t>(inputTensor.size(0)));

    for (int64_t start = 0; start < inputTensor.size(0); start += batchSize) {
        
        const int64_t currentBatchSize = std::min(batchSize, inputTensor.size(0) - start);
    
        auto batch = inputTensor.narrow(0, start, currentBatchSize).to(device);

        auto reconstructed = autoencoder -> forward(batch);
        auto perFlowError = (reconstructed - batch).pow(2).mean(1).to(torch::kCPU).contiguous();
        
        const float* values = perFlowError.data_ptr<float>();

        for (int64_t i = 0; i < currentBatchSize; ++i) {
            if (!std::isfinite(values[i]) || values[i] < 0.0f)
                throw std::runtime_error("Autoencoder produced a non-finite reconstruction error.");
            errors.push_back(values[i]);
        }
    }
    return errors;
}


// ----- FEATURE ERRORS CALCULATION -----
// How much "each feature" is anormal?

torch::Tensor calculateFeatureErrors(const AnomalyModel& autoencoder, const torch::Tensor& inputTensor, int64_t batchSize){

    if(batchSize <= 0 || inputTensor.dim() != 2 || inputTensor.size(1) != autoencoder -> inputSize || inputTensor.size(0) == 0)
        throw std::invalid_argument("Inference requires a nonempty [N, inputSize] tensor and positive batch size.");

    const torch::Device device = autoencoder -> parameters().front().device();
    autoencoder -> eval();
    torch::NoGradGuard noGrad;

    std::vector<torch::Tensor> parts;

    for(int64_t start = 0; start < inputTensor.size(0); start += batchSize){

        const int64_t currentBatchSize = std::min(batchSize, inputTensor.size(0) - start);

        auto batch = inputTensor.narrow(0, start, currentBatchSize).to(device);
        auto reconstructed = autoencoder -> forward(batch);
        auto featureError = (reconstructed - batch).pow(2).to(torch::kCPU).contiguous();

        parts.push_back(featureError);
    }

    torch::Tensor allErrors = torch::cat(parts, 0);

    if(!torch::isfinite(allErrors).all().item<bool>())
        throw std::runtime_error("Autoencoder produced non-finite feature errors.");

    return allErrors;
}


// ----- WEIGHTED SCORES CALCULATION -----
// How much the flows are anormal, weighted by the typical error of each feature.

std::vector<float> calculateWeightedScores(const torch::Tensor& featureErrors, const torch::Tensor& featureScale) {
    if (featureErrors.dim() != 2 || featureScale.dim() != 1 || featureErrors.size(1) != featureScale.size(0))
        throw std::invalid_argument("Feature errors [N, F] and feature scale [F] do not match.");

    const torch::Tensor scores = (featureErrors / featureScale).mean(1).contiguous();

    if (!torch::isfinite(scores).all().item<bool>())
        throw std::runtime_error("Weighted scores contain non-finite values.");

    const float* begin = scores.data_ptr<float>();

    return std::vector<float>(begin, begin + scores.size(0));
}
