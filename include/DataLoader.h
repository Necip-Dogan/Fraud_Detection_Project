#pragma once

#include <string>

struct DatasetStats {
    std::size_t totalRows = 0;
    std::size_t normalCount = 0;
    std::size_t fraudCount = 0;
};

class DataLoader {
private:
    std::string filePath;
    std::string targetColumn;   // name of the label column to locate in the header

public:
    explicit DataLoader(std::string filePath, std::string targetColumn);

    [[nodiscard]] DatasetStats getDatasetStats() const;
};