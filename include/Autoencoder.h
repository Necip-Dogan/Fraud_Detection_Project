#pragma once

#include "AnomalyModel.h"

struct AutoencoderImpl : AnomalyModelImpl {
    torch::nn::Linear encoder1{nullptr};
    torch::nn::Linear encoder2{nullptr};
    torch::nn::Linear encoder3{nullptr};

    torch::nn::Linear decoder1{nullptr};
    torch::nn::Linear decoder2{nullptr};
    torch::nn::Linear decoder3{nullptr};

    explicit AutoencoderImpl(int64_t inputSize, int64_t hidden1 = 64, int64_t hidden2 = 32, int64_t latent = 16);

    torch::Tensor forward(torch::Tensor input) override;
};