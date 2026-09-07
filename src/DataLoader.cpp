#include "DataLoader.h"

#include <string>
#include <fstream>
#include <iostream>
#include <sstream>
#include <utility>

DataLoader::DataLoader(std::string filePath, std::string targetColumn)
    : filePath(std::move(filePath)), targetColumn(std::move(targetColumn)) {}

DatasetStats DataLoader::getDatasetStats() const {
    std::ifstream file(filePath);

    // --- Check if the file is open ---
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filePath << "\n";
        return DatasetStats{};
    }

    // --- Parse header to locate the target column by name ---
    std::string headerLine;
    // Read first row in the file and store it in headerLine. Input: file | Output: headerLine
    // If getLine has not stop parameter, it reads and stores the first line.
    if (!std::getline(file, headerLine)) {
        std::cerr << "Error: File is empty: " << filePath << "\n";
        return DatasetStats{};
    }

    // --- Strip trailing \r if present (Windows line endings) ---
    if (!headerLine.empty() && headerLine.back() == '\r') {
        headerLine.pop_back();
    }

    // size_t : Unsigned integer type used for sizes and counts.
    // std::string::npos : Represents a non-existent position in a string.
    // Means, create a variable named targetIndex, for now, it is set to std::string::npos, which indicates that the target column has not been found yet.
    std::size_t targetIndex = std::string::npos;
    {
        // we need "istringstream" tpye to read with getLine.
        std::istringstream headerStream(headerLine);
        std::string token;
        std::size_t idx = 0;
        while (std::getline(headerStream, token, ',')) {
            if (token == targetColumn) {
                targetIndex = idx;
                break;
            }
            ++idx;
        }
    }

    if (targetIndex == std::string::npos) {
        std::cerr << "Error: Target column '" << targetColumn
                  << "' not found in header of " << filePath << "\n";
        return DatasetStats{};
    }

    // --- Count rows using the located column index ---
    DatasetStats datasetStats;
    std::string line;

    // Read each line in the file, extract the field at targetIndex, and count occurrences of "0" and "1"
    while (std::getline(file, line)) {
        if (line.empty()) continue;

        // Extract the field at targetIndex by splitting on commas
        std::istringstream rowStream(line);
        std::string field;
        std::size_t idx = 0;
        bool found = false;
        while (std::getline(rowStream, field, ',')) {
            if (idx == targetIndex) {
                found = true;
                break;
            }
            ++idx;
        }
        if (!found) continue;

        // Strip trailing \r
        if (!field.empty() && field.back() == '\r') {
            field.pop_back();
        }

        if (field == "0") {
            ++datasetStats.normalCount;
            ++datasetStats.totalRows;
        } else if (field == "1") {
            ++datasetStats.fraudCount;
            ++datasetStats.totalRows;
        }
    }

    return datasetStats;
}
