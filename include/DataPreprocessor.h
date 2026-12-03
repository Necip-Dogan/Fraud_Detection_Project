#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <string>

enum class DatasetType {
    CreditCard,
    PaySim
};

struct ProcessedDataset{
    std::vector<float> features; // Holds all features
    std::vector<std::uint8_t> labels; // Holds the corresponding labels (0 or 1: fraud or not)
    std::size_t featureCount = 0;
};

class DataPreprocessor {
private:
    static bool processCreditCardRow(const std::string& line, ProcessedDataset& dataset);
    static bool processPaySimRow(const std::string& line, ProcessedDataset& dataset);
    static int encodeTransactionType(const std::string& type);
public:
    static bool processRow(const std::string& line, DatasetType datasetType, ProcessedDataset& dataset);
};