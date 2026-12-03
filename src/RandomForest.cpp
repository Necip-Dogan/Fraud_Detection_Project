#include "RandomForest.h"
#include "Config.h"

RandomForest::RandomForest(int treeCount, int maxDepth, int minSampleCount, std::uint32_t seed) :
    treeCount(treeCount), maxDepth(maxDepth), minSampleCount(minSampleCount), seed(seed) 
{
    model = cv::ml::RTrees::create();
    model->setActiveVarCount(RF_ACTIVE_VAR_COUNT);

    cv::Mat priors = (cv::Mat_<float>(1, 2) << RF_NORMAL_PRIOR, RF_FRAUD_PRIOR); // Adjust the prior for the minority class
    model->setPriors(priors);

    model->setMaxDepth(maxDepth);
    model->setMinSampleCount(minSampleCount);
    model->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER, treeCount, RF_TERM_EPSILON));
}

cv::Mat RandomForest::createSamples(const ProcessedDataset& dataset, const std::vector<std::size_t>& indices) const{
    cv::Mat samples(static_cast<int>(indices.size()), static_cast<int>(dataset.featureCount), CV_32F);
    for (std::size_t row = 0; row < indices.size(); ++row) {
        const std::size_t datasetIndex = indices[row];
        float* rowPtr = samples.ptr<float>(static_cast<int>(row));

        for(std::size_t column = 0; column < dataset.featureCount; ++column){
            rowPtr[column] = dataset.features[datasetIndex * dataset.featureCount + column];
        }
    }
    return samples;
}

cv::Mat RandomForest::createLabels(const ProcessedDataset& dataset, const std::vector<std::size_t>& indices) const{
    cv::Mat labels(static_cast<int>(indices.size()), 1, CV_32S);

    for (std::size_t row = 0; row < indices.size(); ++row){
        const std::size_t datasetIndex = indices[row];
        labels.ptr<int>(static_cast<int>(row))[0] = static_cast<int>(dataset.labels[datasetIndex]);
    }
    return labels;
}

bool RandomForest::train(const ProcessedDataset& dataset, const std::vector<std::size_t>& trainIndices) {
    if(dataset.featureCount == 0 || trainIndices.empty()) return false;
    
    cv::setRNGSeed(static_cast<int>(seed));
    cv::Mat samples = createSamples(dataset, trainIndices);
    cv::Mat labels = createLabels(dataset, trainIndices);

    return model->train(samples, cv::ml::ROW_SAMPLE, labels);

}

bool RandomForest::predictScores(const ProcessedDataset& processedDataset, const std::vector<std::size_t>& indices, std::vector<float>& scores) const {
    if (!isTrained() || processedDataset.featureCount == 0 || indices.empty())
        return false;

    cv::Mat samples = createSamples(processedDataset, indices);

    cv::Mat votes;
    model -> getVotes(samples, votes, 0);

    int fraudColumn = -1;

    for (int col = 0; col < votes.cols; ++col) {
        if (votes.at<int>(0, col) == 1) {
            fraudColumn = col;
            break;
        }
    }

    if (fraudColumn == -1)
        return false;

    scores.clear();
    scores.reserve(indices.size());

    for (int row = 1; row < votes.rows; ++row) {
        int totalVotes = 0;

        for (int col = 0; col < votes.cols; ++col)
            totalVotes += votes.at<int>(row, col);

        const int fraudVotes = votes.at<int>(row, fraudColumn);

        scores.push_back(static_cast<float>(fraudVotes) / static_cast<float>(totalVotes));
    }

    return true;
}

bool RandomForest::predict(const ProcessedDataset& processedDataset, const std::vector<std::size_t>& indices, std::vector<std::uint8_t>& predictions) const {
    std::vector<float> scores;

    if (!predictScores(processedDataset, indices, scores))
        return false;

    predictions.clear();
    predictions.reserve(scores.size());

    for (const float score : scores)
        predictions.push_back(static_cast<std::uint8_t>(score >= RF_FRAUD_THRESHOLD));

    return true;
}

bool RandomForest::isTrained() const{
    return !model.empty() && model->isTrained();
}