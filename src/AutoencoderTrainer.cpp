#include "AutoencoderTrainer.h"
#include "AutoencoderInference.h"
#include "RankingMetrics.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
// Gradients larger than this (L2 norm over all parameters) are scaled down to it.
constexpr double kMaxGradientNorm = 1.0;
}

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
) {
    if (epochs <= 0 || batchSize <= 0 || !std::isfinite(learningRate) || learningRate <= 0.0 || modelPath.empty())
        throw std::invalid_argument("Invalid training configuration.");
    if (trainingTensor.dim() != 2 || validationTensor.dim() != 2 || trainingTensor.size(0) == 0 || validationTensor.size(0) == 0 || trainingTensor.size(1) != autoencoder->inputSize || validationTensor.size(1) != autoencoder->inputSize)
        throw std::invalid_argument("Autoencoder requires nonempty [N, inputSize] tensors.");
    if (validationIndices.size() != static_cast<std::size_t>(validationTensor.size(0)))
        throw std::invalid_argument("Validation indices do not match the validation tensor.");
    if (trainingTensor.device().is_cuda() || validationTensor.device().is_cuda())
        throw std::invalid_argument("Training inputs must be CPU tensors; batches are moved to GPU individually.");

    const torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
    std::cout << "Training device: " << device << '\n';
    autoencoder->to(device);

    torch::optim::Adam optimizer(autoencoder->parameters(), torch::optim::AdamOptions(learningRate));

    TrainingResult trainingResult;
    trainingResult.bestValidationPrAuc = -std::numeric_limits<double>::infinity();

    for (int epoch = 0; epoch < epochs; ++epoch) {
        autoencoder->train();
        double totalTrainingLoss = 0.0;
        int64_t clippedBatches = 0;
        int64_t batchCount = 0;

        auto indices = torch::randperm(trainingTensor.size(0)); // CPU indices, reshuffled each epoch

        for (int64_t start = 0; start < trainingTensor.size(0); start += batchSize) {
            const int64_t currentBatchSize = std::min(batchSize, trainingTensor.size(0) - start);
            auto batchIndices = indices.narrow(0, start, currentBatchSize);
            auto batch = trainingTensor.index_select(0, batchIndices).to(device);

            // Reset gradients remains from previous batch.
            optimizer.zero_grad();

            auto output = autoencoder->forward(batch);
            auto loss = torch::mse_loss(output, batch);
            const double lossValue = loss.item<double>();

            if (!std::isfinite(lossValue))
                throw std::runtime_error("Non-finite training loss; check normalization and input values.");

            loss.backward();

            const double gradientNorm = torch::nn::utils::clip_grad_norm_(autoencoder->parameters(), kMaxGradientNorm);
            if(gradientNorm > kMaxGradientNorm)
                ++clippedBatches;
            ++batchCount;

            optimizer.step();

            totalTrainingLoss += lossValue * static_cast<double>(currentBatchSize);
        }

        const double trainingLoss = totalTrainingLoss / static_cast<double>(trainingTensor.size(0));

        // Validation: reconstruction error of every validation row, normal and fraud (eval mode and no-grad inside).
        const std::vector<float> validationScores = calculateReconstructionErrors(autoencoder, validationTensor, batchSize);

        RankingResult validationRankingResult;
        if (!RankingMetrics::calculate(labels, validationIndices, validationScores, validationRankingResult) || !std::isfinite(validationRankingResult.prAuc))
            throw std::runtime_error("Validation PR-AUC could not be calculated.");

        // Validation loss: mean reconstruction error of the normal validation rows (the same value as the MSE loss on them).
        double totalValidationLoss = 0.0;
        std::size_t validationNormalCount = 0;
        for (std::size_t i = 0; i < validationIndices.size(); ++i) {
            if (labels[validationIndices[i]] == 0) {
                totalValidationLoss += validationScores[i];
                ++validationNormalCount;
            }
        }
        if (validationNormalCount == 0)
            throw std::runtime_error("Validation set has no normal rows.");

        const double validationLoss = totalValidationLoss / static_cast<double>(validationNormalCount);
        trainingResult.epochLoss.push_back({epoch + 1, trainingLoss, validationLoss, validationRankingResult.prAuc, validationRankingResult.rocAuc});

        if (validationRankingResult.prAuc > trainingResult.bestValidationPrAuc) {
            trainingResult.bestValidationPrAuc = validationRankingResult.prAuc;
            trainingResult.bestEpoch = epoch + 1;
            torch::save(autoencoder, modelPath);
        }

        std::cout << "Epoch " << epoch + 1 << "/" << epochs << " | Training Loss: " << trainingLoss << " | Validation Loss: " << validationLoss << " | Validation PR-AUC: " << validationRankingResult.prAuc << " | ROC-AUC: " << validationRankingResult.rocAuc << " | Best Epoch: " << trainingResult.bestEpoch << " | Clipped Batches: " << clippedBatches << "/" << batchCount << '\n';
    }
    return trainingResult;
}