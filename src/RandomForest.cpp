#include "RandomForest.h"
#include <opencv2/core.hpp>

RandomForest::RandomForest(int treeCount, int maxDepth, int minSampleCount, std::uint32_t seed) :
    treeCount(treeCount), maxDepth(maxDepth), minSampleCount(minSampleCount), seed(seed) 
{
    model = cv::ml::RTrees::create();
        
    model->setMaxDepth(maxDepth);
    model->setMinSampleCount(minSampleCount);
    model->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, treeCount, 0.01));
}

cv::Mat RandomForest::createSamples(const ProcessedDataset& dataset, const std::vector<std::size_t>& indices) const{
    cv::Mat samples(static_cast<int>(indices.size()), static_cast<int>(dataset.featureCount), CV_32F);
    for (std::size_t row = 0; row < indices.size(); ++row) {
        const std::size_t datasetIndex = indices[row];

        for(std::size_t column = 0; column < dataset.featureCount; ++column){
            samples.at<float>(static_cast<int>(row), static_cast<int>(column)) = static_cast<float>(dataset.features[datasetIndex * dataset.featureCount + column]);
        }
    }
    return samples;
}

cv::Mat RandomForest::createLabels(const ProcessedDataset& dataset, const std::vector<std::size_t>& indices) const{
    cv::Mat labels(static_cast<int>(indices.size()), 1, CV_32S);

    for (std::size_t row = 0; row < indices.size(); ++row){
        const std::size_t datasetIndex = indices[row];
        labels.at<int>(static_cast<int>(row), 0) = static_cast<int>(dataset.labels[datasetIndex]);
    }
    return labels;
}
bool RandomForest::train(const ProcessedDataset& dataset, const DatasetSplit& split){
    if(dataset.featureCount == 0 || split.trainIndices.empty()) return false;
    cv::setRNGSeed(static_cast<int>(seed));
    cv::Mat samples = createSamples(dataset, split.trainIndices);
    cv::Mat labels = createLabels(dataset, split.trainIndices);

    return model -> train(samples, cv::ml::ROW_SAMPLE, labels);
}
bool RandomForest::predict(const ProcessedDataset& dataset, const std::vector<std::size_t>& indices, std::vector<std::uint8_t>& predictions){
    if(!isTrained() || dataset.featureCount == 0 || indices.empty()) return false;

    cv::Mat samples = createSamples(dataset, indices);
    cv::Mat results;
    model -> predict(samples, results);

    predictions.clear();
    predictions.reserve(indices.size());


    for(int row = 0; row < results.rows; ++row){
        predictions.push_back(static_cast<std::uint8_t>(results.at<float>(static_cast<int>(row), 0)));
    }
    return true;
}
bool RandomForest::isTrained() const{
    return !model.empty() && model->isTrained();
}