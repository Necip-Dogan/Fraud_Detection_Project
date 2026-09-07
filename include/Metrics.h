#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct ClassificationMetrics
{
    std::size_t truePositive = 0;
    std::size_t trueNegative = 0;
    std::size_t falsePositive = 0;
    std::size_t falseNegative = 0;

    double accuracy = 0.0;
    double precision = 0.0;
    double recall = 0.0;
    double f1Score = 0.0;
};

class Metrics
{
public:
    static bool calculate(
        const std::vector<std::uint8_t>& labels,
        const std::vector<std::size_t>& indices,
        const std::vector<std::uint8_t>& predictions,
        ClassificationMetrics& result
    );
};