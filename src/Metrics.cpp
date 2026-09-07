#include "Metrics.h"

bool Metrics::calculate(
    const std::vector<std::uint8_t>& labels,
    const std::vector<std::size_t>& indices,
    const std::vector<std::uint8_t>& predictions,
    ClassificationMetrics& result)
{
    if (indices.empty())
        return false;

    if (indices.size() != predictions.size())
        return false;

    result = ClassificationMetrics{};

    for (std::size_t i = 0; i < indices.size(); ++i)
    {
        std::size_t datasetIndex = indices[i];

        if (datasetIndex >= labels.size())
            return false;

        std::uint8_t actual = labels[datasetIndex];
        std::uint8_t predicted = predictions[i];

        if ((actual != 0 && actual != 1) ||
            (predicted != 0 && predicted != 1))
        {
            return false;
        }

        if (actual == 1 && predicted == 1)
            result.truePositive++;

        else if (actual == 0 && predicted == 0)
            result.trueNegative++;

        else if (actual == 0 && predicted == 1)
            result.falsePositive++;

        else if (actual == 1 && predicted == 0)
            result.falseNegative++;
    }

    const double total =
        static_cast<double>(indices.size());

    result.accuracy =
        static_cast<double>(
            result.truePositive + result.trueNegative
        ) / total;

    const std::size_t predictedPositive =
        result.truePositive + result.falsePositive;

    if (predictedPositive > 0)
    {
        result.precision =
            static_cast<double>(result.truePositive) /
            predictedPositive;
    }

    const std::size_t actualPositive =
        result.truePositive + result.falseNegative;

    if (actualPositive > 0)
    {
        result.recall =
            static_cast<double>(result.truePositive) /
            actualPositive;
    }

    if (result.precision + result.recall > 0.0)
    {
        result.f1Score =
            2.0 * result.precision * result.recall /
            (result.precision + result.recall);
    }

    return true;
}