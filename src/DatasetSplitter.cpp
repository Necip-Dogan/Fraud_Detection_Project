#include "DatasetSplitter.h"

#include <algorithm>
#include <random>
#include <vector>

bool DatasetSplitter::stratifiedSplit(const std::vector<std::uint8_t>& labels, double trainRatio, double validationRatio, DatasetSplit& split, std::uint32_t seed){
    
    if(labels.empty() || trainRatio <= 0.0 || validationRatio <= 0.0 || trainRatio + validationRatio >= 1.0) return false;

    std::vector<std::size_t> normalIndices;
    std::vector<std::size_t> fraudIndices;

    for(std::size_t i = 0; i < labels.size(); ++i){

        if(labels[i] == 0) normalIndices.push_back(i);
        else if(labels[i] == 1) fraudIndices.push_back(i);
        else return false; // Invalid label
    }

    std::mt19937 generator(seed);

    std::shuffle(normalIndices.begin(), normalIndices.end(), generator);
    std::shuffle(fraudIndices.begin(), fraudIndices.end(), generator);

    std::size_t normalTrainCount = static_cast<std::size_t>(normalIndices.size() * trainRatio);
    std::size_t normalValidationCount = static_cast<std::size_t>(normalIndices.size() * validationRatio);

    std::size_t fraudTrainCount = static_cast<std::size_t>(fraudIndices.size() * trainRatio);
    std::size_t fraudValidationCount = static_cast<std::size_t>(fraudIndices.size() * validationRatio);

    split.trainIndices.clear();
    split.validationIndices.clear();
    split.testIndices.clear();

    split.trainIndices.reserve(normalTrainCount + fraudTrainCount);
    split.validationIndices.reserve(normalValidationCount + fraudValidationCount);
    split.testIndices.reserve(normalIndices.size() + fraudIndices.size() - normalTrainCount - fraudTrainCount - normalValidationCount - fraudValidationCount);
    
    split.trainIndices.insert(split.trainIndices.end(), normalIndices.begin(), normalIndices.begin() + normalTrainCount);
    split.trainIndices.insert(split.trainIndices.end(), fraudIndices.begin(), fraudIndices.begin() + fraudTrainCount);

    split.validationIndices.insert(split.validationIndices.end(), normalIndices.begin() + normalTrainCount, normalIndices.begin() + normalTrainCount + normalValidationCount);
    split.validationIndices.insert(split.validationIndices.end(), fraudIndices.begin() + fraudTrainCount, fraudIndices.begin() + fraudTrainCount + fraudValidationCount);

    split.testIndices.insert(split.testIndices.end(), normalIndices.begin() + normalTrainCount + normalValidationCount, normalIndices.end());
    split.testIndices.insert(split.testIndices.end(), fraudIndices.begin() + fraudTrainCount + fraudValidationCount, fraudIndices.end());

    std::shuffle(split.trainIndices.begin(), split.trainIndices.end(), generator);
    std::shuffle(split.validationIndices.begin(), split.validationIndices.end(), generator);
    std::shuffle(split.testIndices.begin(), split.testIndices.end(), generator);

    return true;
}