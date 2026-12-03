#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct CurvePoint {
    double x = 0.0;
    double y = 0.0;
};

struct RankingResult {
    double rocAuc = 0.0;
    double prAuc = 0.0;
    float bestThreshold =0.0;
    double bestF1 = 0.0;
    std::vector<CurvePoint> rocCurve;
    std::vector<CurvePoint> prCurve;
};

class RankingMetrics {
public:
    static bool calculate(const std::vector<uint8_t>& labels, const std::vector<std::size_t>& indices, const std::vector<float>& scores, RankingResult& rankingResult);
    static bool applyThreshold(const std::vector<float>& scores, float threshold, std::vector<std::uint8_t>& predictions);
    static bool percentileThreshold(const std::vector<float>& scores, double percentile, float& threshold);

};
