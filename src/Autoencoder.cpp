#include "Autoencoder.h"

// Constructor : First create variable, then override.
// Member Initialize List : Directly create the variable with the given value.
AutoencoderImpl::AutoencoderImpl(int64_t inputSize, int64_t hidden1, int64_t hidden2, int64_t latent) : AnomalyModelImpl(inputSize) {
    encoder1 = register_module("encoder1", torch::nn::Linear(inputSize, hidden1));
    encoder2 = register_module("encoder2", torch::nn::Linear(hidden1, hidden2));
    encoder3 = register_module("encoder3", torch::nn::Linear(hidden2, latent));

    decoder1 = register_module("decoder1", torch::nn::Linear(latent, hidden2));
    decoder2 = register_module("decoder2", torch::nn::Linear(hidden2, hidden1));
    decoder3 = register_module("decoder3", torch::nn::Linear(hidden1, inputSize));
}


torch::Tensor AutoencoderImpl::forward(torch::Tensor input) {
    input = torch::relu(encoder1->forward(input));
    input = torch::relu(encoder2->forward(input));
    input = torch::relu(encoder3->forward(input));

    input = torch::relu(decoder1->forward(input));
    input = torch::relu(decoder2->forward(input));
    input = decoder3->forward(input);

    return input;
}