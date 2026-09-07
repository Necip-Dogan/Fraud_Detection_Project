#include "RandomForest.h"
#include <opencv2/core.hpp>

RandomForest::RandomForest(int treeCount, int maxDepth, int minSampleCount, std::uint32_t seed) :
    treeCount(treeCount), maxDepth(maxDepth), minSampleCount(minSampleCount), seed(seed) 
{
    model = cv::ml::RTrees::create();
    model->setActiveVarCount(8); // Set the number of features to consider at each split

    cv::Mat priors = (cv::Mat_<float>(1, 2) << 1.0f, 3.0f); // Adjust the prior for the minority class
    model->setPriors(priors);

    model->setMaxDepth(maxDepth);
    model->setMinSampleCount(minSampleCount);
    model->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER, treeCount, 0.01));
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

    return model->train(samples, cv::ml::ROW_SAMPLE, labels);

}

bool RandomForest::predict(
    const ProcessedDataset& dataset,
    const std::vector<std::size_t>& indices,
    std::vector<std::uint8_t>& predictions)
{
    if (!isTrained() || dataset.featureCount == 0 || indices.empty())
        return false;

    cv::Mat samples = createSamples(dataset, indices);

    cv::Mat votes;
    model->getVotes(samples, votes, 0);

    // İlk satırda class değerleri var. Fraud class'ının (1) sütununu bul.
    int fraudColumn = -1;

    for (int col = 0; col < votes.cols; ++col) {
        if (votes.at<int>(0, col) == 1) {
            fraudColumn = col;
            break;
        }
    }

    if (fraudColumn == -1)
        return false;

    predictions.clear();
    predictions.reserve(indices.size());

    constexpr float fraudThreshold = 0.30f;

    // 0. satır class isimleri olduğu için 1'den başlıyoruz.
    for (int row = 1; row < votes.rows; ++row) {

        int totalVotes = 0;

        for (int col = 0; col < votes.cols; ++col) {
            totalVotes += votes.at<int>(row, col);
        }

        int fraudVotes = votes.at<int>(row, fraudColumn);

        float fraudRatio =
            static_cast<float>(fraudVotes) /
            static_cast<float>(totalVotes);

        predictions.push_back(
            static_cast<std::uint8_t>(fraudRatio >= fraudThreshold)
        );
    }

    return true;
}

bool RandomForest::isTrained() const{
    return !model.empty() && model->isTrained();
}