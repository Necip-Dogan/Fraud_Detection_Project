#pragma once

#include "RankingMetrics.h"
#include "AutoencoderTrainer.h"
#include "ClassifierTrainer.h"

#include <string>

class ResultWriter {
public:
    static bool writeRankingCurves(const RankingResult& rankingResult, const std::string& filePrefix);
    static bool writeAutoencoderHistory(const TrainingResult& trainingResult, const std::string& filePath);
    static bool writeClassifierHistory(const ClassifierTrainingResult& classifierTrainingResult, const std::string& filePath);
};
