#include "GruClassifier.h"

#include <array>
#include <cstdint>
#include <torch/nn/modules/linear.h>
#include <torch/nn/modules/rnn.h>
#include <torch/nn/options/rnn.h>
#include <torch/serialize/input-archive.h>

#include "AnomalyModel.h"

GruClassifierImpl::GruClassifierImpl(int64_t inputSize, int64_t hiddenSize, int64_t headSize)
    : inputSize(inputSize) {
    encoder  = register_module("encoder",  torch::nn::GRU(torch::nn::GRUOptions(1, hiddenSize).batch_first(true)));
    hiddenLayer = register_module("hiddenLayer", torch::nn::Linear(hiddenSize, headSize));
    outputLayer = register_module("outputLayer", torch::nn::Linear(headSize, 1));
}

torch::Tensor GruClassifierImpl::forward(torch::Tensor input) {
    // [N, F] -> [N, F, 1]: F time steps, one value per step.
    auto sequence = input.unsqueeze(2);

    // Encoder reads all F steps; only its final memory is kept.
    auto encoderHidden = std::get<1>(encoder->forward(sequence));     // [1, N, H]
    auto headOutput = torch::relu(hiddenLayer -> forward(encoderHidden.squeeze(0))); // [N, head]

    return outputLayer->forward(headOutput).squeeze(1); // [N] logits

}
