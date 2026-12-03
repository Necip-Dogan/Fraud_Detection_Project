#include "ClassifierTrainer.h"
#include "ClassifierInference.h"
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
) {
    if (epochs <= 0 || batchSize <= 0 || !std::isfinite(learningRate) || learningRate <= 0.0 || !std::isfinite(positiveWeight) || positiveWeight <= 0.0 || modelPath.empty())
        throw std::invalid_argument("Invalid training configuration.");
    if (trainingTensor.dim() != 2 || validationTensor.dim() != 2 || trainingTensor.size(0) == 0 || validationTensor.size(0) == 0 || trainingTensor.size(1) != gruClassifier->inputSize || validationTensor.size(1) != gruClassifier->inputSize)
        throw std::invalid_argument("GRU classifier requires nonempty [N, inputSize] tensors.");
    if (trainingLabels.dim() != 1 || trainingLabels.size(0) != trainingTensor.size(0) || validationIndices.size() != static_cast<std::size_t>(validationTensor.size(0)))
        throw std::invalid_argument("Labels do not match the input tensors.");
    if (trainingTensor.device().is_cuda() || validationTensor.device().is_cuda() || trainingLabels.device().is_cuda())
        throw std::invalid_argument("Training inputs must be CPU tensors; batches are moved to GPU individually.");

    const torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
    std::cout << "Training device: " << device << '\n';
    gruClassifier->to(device);

    torch::optim::Adam optimizer(gruClassifier->parameters(), torch::optim::AdamOptions(learningRate));

    // Each fraud row counts positiveWeight times in the loss.
    const torch::Tensor positiveWeightTensor = torch::tensor({positiveWeight}, torch::TensorOptions().device(device));
    const auto lossOptions = torch::nn::functional::BinaryCrossEntropyWithLogitsFuncOptions().pos_weight(positiveWeightTensor);

    ClassifierTrainingResult classifierTrainingResult;
    classifierTrainingResult.bestValidationPrAuc = -std::numeric_limits<double>::infinity();

    for (int epoch = 0; epoch < epochs; ++epoch) {
        gruClassifier->train();
        double totalTrainingLoss = 0.0;
        int64_t clippedBatches = 0;
        int64_t batchCount = 0;

        auto indices = torch::randperm(trainingTensor.size(0)); // CPU indices, reshuffled each epoch

        for (int64_t start = 0; start < trainingTensor.size(0); start += batchSize) {
            const int64_t currentBatchSize = std::min(batchSize, trainingTensor.size(0) - start);
            auto batchIndices = indices.narrow(0, start, currentBatchSize);
            auto batch = trainingTensor.index_select(0, batchIndices).to(device);
            auto batchLabels = trainingLabels.index_select(0, batchIndices).to(device);

            // Reset gradients remains from previous batch.
            optimizer.zero_grad();

            auto logits = gruClassifier->forward(batch);
            auto loss = torch::nn::functional::binary_cross_entropy_with_logits(logits, batchLabels, lossOptions);
            const double lossValue = loss.item<double>();

            if (!std::isfinite(lossValue))
                throw std::runtime_error("Non-finite training loss; check normalization and input values.");

            loss.backward();

            const double gradientNorm = torch::nn::utils::clip_grad_norm_(gruClassifier->parameters(), kMaxGradientNorm);
            if (gradientNorm > kMaxGradientNorm)
                ++clippedBatches;
            ++batchCount;

            optimizer.step();

            totalTrainingLoss += lossValue * static_cast<double>(currentBatchSize);
        }

        const double trainingLoss = totalTrainingLoss / static_cast<double>(trainingTensor.size(0));

        // Validation: rank all validation rows by fraud probability (eval mode and no-grad inside).
        const std::vector<float> validationScores = calculateClassifierScores(gruClassifier, validationTensor, batchSize);

        RankingResult validationRankingResult;
        if (!RankingMetrics::calculate(labels, validationIndices, validationScores, validationRankingResult) || !std::isfinite(validationRankingResult.prAuc))
            throw std::runtime_error("Validation PR-AUC could not be calculated.");

        classifierTrainingResult.classifierEpochs.push_back({epoch + 1, trainingLoss, validationRankingResult.prAuc, validationRankingResult.rocAuc});

        if (validationRankingResult.prAuc > classifierTrainingResult.bestValidationPrAuc) {
            classifierTrainingResult.bestValidationPrAuc = validationRankingResult.prAuc;
            classifierTrainingResult.bestEpoch = epoch + 1;
            torch::save(gruClassifier, modelPath);
        }

        std::cout << "Epoch " << epoch + 1 << "/" << epochs << " | Training Loss: " << trainingLoss << " | Validation PR-AUC: " << validationRankingResult.prAuc << " | ROC-AUC: " << validationRankingResult.rocAuc << " | Best Epoch: " << classifierTrainingResult.bestEpoch << " | Clipped Batches: " << clippedBatches << "/" << batchCount << '\n';
    }
    return classifierTrainingResult;
}