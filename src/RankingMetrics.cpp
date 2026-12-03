#include "RankingMetrics.h"

#include <algorithm>
#include <cmath>
#include <limits>

bool RankingMetrics::calculate(const std::vector<std::uint8_t>& labels, const std::vector<std::size_t>& indices, const std::vector<float>& scores, RankingResult& rankingResult) {
    if (indices.empty() || indices.size() != scores.size())
        return false;

    struct Item {
        float score;
        bool fraud;
    };

    std::vector<Item> items;
    items.reserve(indices.size());
    std::size_t totalPositive = 0;

    for (std::size_t i = 0; i < indices.size(); ++i) {
        const std::size_t datasetIndex = indices[i];
        if (datasetIndex >= labels.size())
            return false;

        const std::uint8_t label = labels[datasetIndex];
        if ((label != 0 && label != 1) || !std::isfinite(scores[i]))
            return false;

        items.push_back({scores[i], label == 1});
        if (label == 1)
            ++totalPositive;
    }
    const std::size_t totalNegative = items.size() - totalPositive;

    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.score > b.score; });

    const double undefined = std::numeric_limits<double>::quiet_NaN();

    rankingResult = RankingResult{};
    rankingResult.rocAuc = (totalPositive == 0 || totalNegative == 0) ? undefined : 0.0;
    rankingResult.prAuc = (totalPositive == 0) ? undefined : 0.0;
    rankingResult.bestThreshold = std::numeric_limits<float>::quiet_NaN();
    rankingResult.rocCurve.push_back({0.0, 0.0});
    rankingResult.prCurve.push_back({0.0, 1.0});

    std::size_t tp = 0;
    std::size_t fp = 0;
    double previousFpr = 0.0;
    double previousRecall = 0.0;

    // A curve point is stored whenever recall or FPR has moved by at least this much (~1000-2000 points per curve).
    constexpr double curvePointStep = 0.001;
    double lastSampledRecall = 0.0;
    double lastSampledFpr = 0.0;

    for (std::size_t i = 0; i < items.size();) {
        std::size_t end = i;

        while (end < items.size() && items[end].score == items[i].score) {
            if (items[end].fraud)
                ++tp;
            else
                ++fp;
            ++end;
        }

        const double recall = totalPositive > 0 ? static_cast<double>(tp) / static_cast<double>(totalPositive) : 0.0;
        const double fpr = totalNegative > 0 ? static_cast<double>(fp) / static_cast<double>(totalNegative) : 0.0;
        const double precision = static_cast<double>(tp) / static_cast<double>(tp + fp);

        if (std::isfinite(rankingResult.rocAuc))
            rankingResult.rocAuc += (fpr - previousFpr) * (recall + previousRecall) * 0.5; // trapezoid
        if (std::isfinite(rankingResult.prAuc))
            rankingResult.prAuc += (recall - previousRecall) * precision; // average precision

        const std::size_t fn = totalPositive - tp;
        const double f1 = static_cast<double>(2 * tp) / static_cast<double>(2 * tp + fp + fn);
        if (f1 > rankingResult.bestF1) {
            rankingResult.bestF1 = f1;
            rankingResult.bestThreshold = items[i].score;
        }

        previousFpr = fpr;
        previousRecall = recall;

        if (end == items.size() || recall - lastSampledRecall >= curvePointStep || fpr - lastSampledFpr >= curvePointStep) {
            rankingResult.rocCurve.push_back({fpr, recall});
            rankingResult.prCurve.push_back({recall, precision});
            lastSampledRecall = recall;
            lastSampledFpr = fpr;
        }

        i = end;
    }

    return true;
}

bool RankingMetrics::applyThreshold(const std::vector<float> &scores, float threshold, std::vector<std::uint8_t> &predictions) {
    if (scores.empty() || !std::isfinite(threshold))
        return false;

    predictions.clear();
    predictions.reserve(scores.size());

    for (const float score : scores) {
        if (!std::isfinite(score))
            return false;

        predictions.push_back(static_cast<std::uint8_t>(score >= threshold));
    }

    return true;
}

bool RankingMetrics::percentileThreshold(const std::vector<float>& scores, double percentile, float& threshold) {
    if (scores.empty() || !std::isfinite(percentile) || percentile <= 0.0 || percentile > 100.0)
        return false;

    for (const float score : scores)
        if (!std::isfinite(score))
            return false;

    std::vector<float> sortedScores = scores;
    std::sort(sortedScores.begin(), sortedScores.end());

    const std::size_t index = static_cast<std::size_t>(std::ceil(percentile / 100.0 * static_cast<double>(sortedScores.size()))) - 1;
    threshold = sortedScores[index];

    return true;
}