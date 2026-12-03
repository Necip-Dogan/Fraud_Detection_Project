#pragma once

#include <torch/torch.h>
#include <cstdint>

struct GruClassifierImpl : torch::nn::Module {
    torch::nn::GRU encoder{nullptr};
    torch::nn::Linear hiddenLayer{nullptr};
    torch::nn::Linear outputLayer{nullptr};

    int64_t inputSize;

    explicit GruClassifierImpl(int64_t inputSize, int64_t hiddenSize = 32, int64_t headSize = 16);

    torch::Tensor forward(torch::Tensor input);
};

TORCH_MODULE(GruClassifier);