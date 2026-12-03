#pragma once

#include "DataPreprocessor.h"

#include <torch/torch.h>

#include <cstddef>
#include <vector>

class FeatureScaler {
private:
    std::vector<float> minValues;
    std::vector<float> maxValues;
    std::size_t featureCount = 0;
    bool fitted = false;

    static float signedLog1p(float value);
    float transformValue(float value, std::size_t column) const;

public:
    bool fit(const ProcessedDataset& processedDataset, const std::vector<std::size_t>& trainIndices);
    bool isFitted() const { return fitted; }

    torch::Tensor toTensor(const ProcessedDataset& processedDataset, const std::vector<std::size_t>& indices) const;
    static torch::Tensor labelsToTensor(const ProcessedDataset& processsedDataset, const std::vector<std::size_t>& indices);
};
