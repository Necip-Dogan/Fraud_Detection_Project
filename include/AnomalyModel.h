#pragma once

#include <torch/torch.h>
#include <memory>

// Common base for every anomaly model: takes [N, F], returns its reconstruction [N, F].
struct AnomalyModelImpl : torch::nn::Module {
    explicit AnomalyModelImpl(int64_t inputSize) : inputSize(inputSize) {}
    virtual ~AnomalyModelImpl() = default;

    virtual torch::Tensor forward(torch::Tensor input) = 0;

    int64_t inputSize; // number of input features (also output size)
};

using AnomalyModel = std::shared_ptr<AnomalyModelImpl>;