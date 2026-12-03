#include "FeatureScaler.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <cstdint>
#include <stdexcept>

float FeatureScaler::signedLog1p(float value) {
    return std::copysign(std::log1p(std::abs(value)), value);
}

float FeatureScaler::transformValue(float value, std::size_t column) const {
    const float logValue = signedLog1p(value);
    const double range = static_cast<double>(maxValues[column]) - minValues[column];

    if (range == 0.0)
        return 0.0f;

    return static_cast<float>((static_cast<double>(logValue) - minValues[column]) / range);
}

bool FeatureScaler::fit(const ProcessedDataset &processedDataset, const std::vector<std::size_t> &trainIndices) {
    const std::size_t columnCount = processedDataset.featureCount;
    if (columnCount == 0 || trainIndices.empty())
        return false;
    const std::size_t rowCount = processedDataset.labels.size();
    if (processedDataset.features.size() != rowCount * columnCount)
        return false;

    std::vector<float> newMinValues(columnCount, std::numeric_limits<float>::max());
    std::vector<float> newMaxValues(columnCount, std::numeric_limits<float>::lowest());

    for (const std::size_t datasetIndex : trainIndices) {
        if (datasetIndex >= rowCount)
            return false;

        const std::size_t rowStart = datasetIndex * columnCount;

        for (std::size_t column = 0; column < columnCount; ++column) {
            const float rawValue = processedDataset.features[rowStart + column];
            if (!std::isfinite(rawValue))
                return false;

            const float logValue = signedLog1p(rawValue);
            newMinValues[column] = std::min(newMinValues[column], logValue);
            newMaxValues[column] = std::max(newMaxValues[column], logValue);
        }
    }

    minValues = std::move(newMinValues);
    maxValues = std::move(newMaxValues);
    featureCount = columnCount;
    fitted = true;

    return true;
}

torch::Tensor FeatureScaler::toTensor(const ProcessedDataset &processedDataset, const std::vector<std::size_t> &indices) const {
    if (!fitted)
        throw std::runtime_error("FeatureScaler::toTensor(): FeatureScaler failed to fit");
    if (processedDataset.featureCount != featureCount)
        throw std::invalid_argument("Feature count does not match the fitted scaler.");
    if (indices.empty())
        throw std::invalid_argument("Feature indices are empty.");

    const std::size_t rowCount = processedDataset.labels.size();
    if (processedDataset.features.size() != rowCount * featureCount)
        throw std::invalid_argument("Dataset size is inconsistent.");

    torch::Tensor tensor = torch::empty(
    {static_cast<std::int64_t>(indices.size()), static_cast<std::int64_t>(featureCount)},
    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU)
    );

    float* destination = tensor.data_ptr<float>();

    for (std::size_t row = 0; row < indices.size(); ++row) {
        const std::size_t datasetIndex = indices[row];
        if (datasetIndex >= rowCount)
            throw std::invalid_argument("Dataset index out of range");

        const std::size_t rowStart = datasetIndex * featureCount;
        float* rowPtr = destination + row * featureCount;

        for (std::size_t column = 0; column < featureCount; ++column) {
            const float scaled = transformValue(processedDataset.features[rowStart + column], column);
            if (!std::isfinite(scaled))
                throw std::runtime_error("Non-finite scaled feature value.");

            rowPtr[column] = scaled;
        }
    }

    return tensor;
}

torch::Tensor FeatureScaler::labelsToTensor(const ProcessedDataset& processedDataset, const std::vector<std::size_t>& indices) {
    if (indices.empty())
        throw std::invalid_argument("Cannot create a label tensor from empty indices.");

    const std::size_t rowCount = processedDataset.labels.size();

    torch::Tensor tensor = torch::empty(
        {static_cast<std::int64_t>(indices.size())},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU));

    float* destination = tensor.data_ptr<float>();

    for (std::size_t row = 0; row < indices.size(); ++row) {
        const std::size_t datasetIndex = indices[row];
        if (datasetIndex >= rowCount)
            throw std::invalid_argument("Dataset index out of range.");

        const std::uint8_t label = processedDataset.labels[datasetIndex];
        if (label != 0 && label != 1)
            throw std::invalid_argument("Label must be 0 or 1.");

        destination[row] = static_cast<float>(label);
    }

    return tensor;
}
