#include "DataPreprocessor.h"

#include <sstream>
#include <array>
#include <exception>


// ----- ENCODE TRANSACTION TYPE -----
// Spesific Function to PaySim Dataset to encode the transaction type into a one-hot encoded vector

int DataPreprocessor::encodeTransactionType(const std::string& type){
    if (type == "CASH_IN") return 0;
    else if(type == "CASH_OUT") return 1;
    else if(type == "DEBIT") return 2;
    else if(type == "PAYMENT") return 3;
    else if(type == "TRANSFER") return 4;
    else return -1;
}


// ----- PROCESS ROW -----
// This function determines which dataset type is being processed and calls the appropriate processing function (processCreditCardRow or processPaySimRow) based on the dataset type.

bool DataPreprocessor::processRow(const std::string& line, DatasetType datasetType, ProcessedDataset& dataset){
    switch (datasetType) {
        case DatasetType::CreditCard:
            return processCreditCardRow(line, dataset);
        case DatasetType::PaySim:
            return processPaySimRow(line, dataset);
        default:
            return false;
    }
}


// ----- BALANCED DATASET PROCESSING -----

bool DataPreprocessor::processCreditCardRow(const std::string& line, ProcessedDataset& dataset){

    std::istringstream ss(line);
    std::string token;
    std::array<float, 29> features{}; // V1 to V28 + Amount
    std::uint8_t label = 0;

    std::size_t columnIndex = 0;

    try{
        while(std::getline(ss, token, ',')){
            if(columnIndex == 0){
                /* Skip the first column (ID)*/
            }
            else if(columnIndex >= 1 && columnIndex <= 29){
                features[columnIndex - 1] = std::stof(token);
            }
            else if(columnIndex == 30){
                int parsedLabel = std::stoi(token);
                if(parsedLabel != 0 && parsedLabel != 1)
                    return false; // Invalid label
                label = static_cast<std::uint8_t>(parsedLabel);
            }
            columnIndex++;
        }
    }
    catch(const std::exception&) {
        return false;
    }

    // Num of columns control
    if(columnIndex != 31) {
        return false;
    }
    
    dataset.features.insert(dataset.features.end(), features.begin(), features.end());
    dataset.labels.push_back(label);
    dataset.featureCount = 29; // V1 to V28 + Amount
    return true;   
}


// ----- IMBALANCED DATASET PROCESSING -----

bool DataPreprocessor::processPaySimRow(const std::string& line, ProcessedDataset& dataset){
    std::istringstream ss(line);
    std::string token;
    // step, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest
    // CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER | Total : 11 features
    std::array<float, 11> features{}; // Initialize all elements to 0
    std::uint8_t label = 0;

    std::size_t columnIndex = 0;

    try{
        while(std::getline(ss, token, ',')){
            if(columnIndex == 0){
                features[0] = std::stof(token); // step
            }
            else if(columnIndex == 1){
                int encodedType = encodeTransactionType(token);
                if(encodedType == -1) return false;

                features[1 + encodedType] = 1.0;
            }
            else if(columnIndex == 2) features[6] = std::stof(token);
            else if(columnIndex == 3){/*Skip*/}
            else if(columnIndex == 4) features[7] = std::stof(token);
            else if(columnIndex == 5) features[8] = std::stof(token);
            else if(columnIndex == 6) {/*Skip*/}
            else if(columnIndex == 7) features[9] = std::stof(token);
            else if(columnIndex == 8) features[10] = std::stof(token);

            else if(columnIndex == 9) {
                int parsedLabel = std::stoi(token);
                if(parsedLabel != 0 && parsedLabel != 1) return false; // Invalid label
                label =static_cast<std::uint8_t>(parsedLabel);
            }
            else if(columnIndex == 10){/*Skip*/}
            columnIndex++;
        }
    }
    catch(const std::exception&) {
        return false;
    }
    if(columnIndex != 11) return false;

    dataset.features.insert(dataset.features.end(), features.begin(), features.end());
    dataset.labels.push_back(label);
    dataset.featureCount = 11;
    return true;
}