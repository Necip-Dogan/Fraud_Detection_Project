# Fraud Detection: Autoencoder and GRU Networks vs. Tree-Based Models (C++)

A C++20 project that compares two artificial neural network (ANN) models with two conventional machine learning models for fraud detection in financial transactions:

| Model | Type | Library |
|---|---|---|
| **Autoencoder (AE)** | ANN, unsupervised (anomaly detection) | LibTorch (GPU) |
| **GRU classifier** | ANN, supervised | LibTorch (GPU) |
| **Random Forest (RF)** | Conventional ML | OpenCV `ml` (CPU) |
| **XGBoost (XGB)** | Conventional ML | XGBoost C API (GPU) |

All four models are trained and evaluated in a single run on two public datasets, using the **same train/validation/test split** and the **same metrics**.

Course project, Artificial Neural Networks, Ankara University, Fall 2026–2027.

## Results (test set)

**PaySim** (highly imbalanced: 822 fraud vs. 635,442 normal transactions in the test set)

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | Missed frauds (FN) | False alarms (FP) |
|---|---|---|---|---|---|---|---|
| Random Forest | 89.75 | 88.44 | 89.09 | 0.9629 | 0.9036 | 95 | 83 |
| XGBoost | 93.03 | 91.00 | 92.00 | 0.9995 | 0.9705 | 74 | 56 |
| Autoencoder | 97.24 | 51.34 | 67.20 | 0.9273 | 0.5505 | 400 | 12 |
| **GRU** | **96.16** | **97.57** | **96.86** | **0.9996** | **0.9945** | **20** | 32 |

**Credit Card 2023** (balanced: 28,432 fraud vs. 28,432 normal transactions in the test set)

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | FN | FP |
|---|---|---|---|---|---|---|---|
| Random Forest | 99.55 | 100.00 | 99.77 | 0.99996 | 0.99993 | 0 | 129 |
| XGBoost | 99.97 | 100.00 | 99.99 | 0.99999 | 0.99999 | 0 | 8 |
| Autoencoder | 96.35 | 88.36 | 92.18 | 0.9622 | 0.9714 | 3310 | 952 |
| GRU | 99.90 | 99.98 | 99.94 | 0.99997 | 0.99996 | 5 | 28 |

Main observations:
- On PaySim, the GRU classifier misses 20 of 822 frauds, against 74 for XGBoost and 95 for Random Forest.
- The balanced dataset is close to saturated for every supervised model; XGBoost is best there by a few rows.
- The autoencoder never sees labels during training. It has high precision but finds only about half of the PaySim frauds: frauds that look like normal transactions are reconstructed well and missed.
- On PaySim, ROC-AUC looks good even for the autoencoder (0.93) while its PR-AUC is 0.55. On highly imbalanced data, PR-AUC is the more informative measure.

The RF and XGBoost decision thresholds were tuned by hand earlier in the project (recall-oriented). The program also prints an extra row for each of them with a threshold chosen on the validation set, using the same rule as the ANN models. On PaySim this leaves the F1 score unchanged (RF 89.09, XGBoost 92.02), so the threshold choice does not explain the difference between the models.

## Datasets

The datasets are not included in this repository because of their size. Download them from Kaggle and place them in a `Datas/` folder in the project root, with these exact file names:

| Dataset | Source | Save as | Rows |
|---|---|---|---|
| Credit Card Fraud Detection Dataset 2023 | [Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023) | `Datas/BalancedData.csv` | 568,630 (50% fraud) |
| PaySim, Synthetic Financial Datasets For Fraud Detection | [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) | `Datas/ImbalancedData.csv` | 6,362,620 (8,213 fraud, 0.13%) |

Columns used:
- **Credit Card 2023:** `V1`–`V28` and `Amount` (29 inputs); target `Class`. The `id` column is skipped.
- **PaySim:** `step`, `type` (one-hot encoded into 5 columns), `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest` (11 inputs); target `isFraud`. `nameOrig`, `nameDest` and `isFlaggedFraud` are skipped.

## Method

- **Split:** stratified 80% / 10% / 10% train / validation / test, fixed seed 42. All four models use exactly the same indices.
- **Preprocessing (ANN models only):** signed `log1p` followed by min-max scaling. The scaler is fitted on the training rows only and then applied to validation and test rows. Tree models use the raw features.
- **Autoencoder:** fully connected `F → 64 → 32 → latent → 32 → 64 → F` with ReLU (latent 8 for Credit Card, 4 for PaySim). Trained with MSE on **normal training transactions only**. Score = reconstruction error per row.
- **GRU classifier:** each row is read as a sequence of its `F` features. `GRU(1 → 32)` → last hidden state → `Linear(32 → 16)` + ReLU → `Linear(16 → 1)` (logit). 3,905 parameters. Trained on all training rows with BCE-with-logits and a positive class weight (1 for Credit Card, 10 for PaySim).
- **Random Forest:** 5 trees, max depth 20, class priors 1:3.
- **XGBoost:** 100 rounds, max depth 6, eta 0.3, `scale_pos_weight` 1.6, GPU.
- **Model selection for AE and GRU:** the checkpoint is the epoch with the highest validation PR-AUC. The decision threshold is the value that maximises F1 on the validation set. The test set is used only for the final measurement.
- **Metrics:** confusion matrix, precision, recall, F1, ROC-AUC and PR-AUC (average precision), for every model.

## Requirements

The project was developed and tested on Windows with MSVC (CLion, Release build) and an NVIDIA GPU.

- CMake 3.20 or newer, a C++20 compiler
- OpenCV with the `core` and `ml` modules
- XGBoost built with CUDA support
- LibTorch (CUDA build). Only the Release build of LibTorch is supported here, so build the project in **Release** mode.

The library locations are set in `CMakeLists.txt` through `CMAKE_PREFIX_PATH` (`C:/Libraries/xgboost-install-gpu` and `C:/Libraries/libtorch`). Change them to match your installation. The LibTorch and XGBoost DLLs are copied next to the executable after each build.

Without a GPU, set `XGB_DEVICE` to `"cpu"` in `include/Config.h`. The LibTorch models fall back to the CPU automatically, but training is much slower.

## Build and run

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Run the executable with the **project root as the working directory**, because the dataset paths (`Datas/...`) are relative.

A full run (all four models, both datasets) takes about 20–25 minutes on the author's machine; most of it is GRU training on PaySim (~10 minutes) and Random Forest on the CPU (~3 minutes).

### Output

- **Console:** dataset statistics, training progress per epoch, and for every model the confusion matrix, precision, recall, F1, ROC-AUC and PR-AUC.
- **`Models/`:** best AE and GRU checkpoints (`ae_balanced.pt`, `ae_paysim.pt`, `gru_balanced.pt`, `gru_paysim.pt`).
- **`Results/`:** 20 CSV files for plotting:
  - `{balanced,paysim}_{rf,xgb,ae,gru}_pr.csv`: precision-recall curve (`recall,precision`)
  - `{balanced,paysim}_{rf,xgb,ae,gru}_roc.csv`: ROC curve (`fpr,tpr`)
  - `{balanced,paysim}_{ae,gru}_history.csv`: training loss and validation PR-AUC / ROC-AUC per epoch

`Datas/`, `Models/` and `Results/` are not tracked by git.

## Configuration

All settings are in `include/Config.h`:

| Setting | Value |
|---|---|
| `RUN_RF`, `RUN_XGB`, `RUN_AE`, `RUN_GRU` | Turn each model on or off |
| `TRAIN_RATIO`, `VALIDATION_RATIO`, `SEED` | 0.8, 0.1, 42 |
| `RF_TREE_COUNT`, `RF_MAX_DEPTH`, `RF_FRAUD_THRESHOLD` | 5, 20, 0.30 |
| `XGB_NUM_BOOST_ROUND`, `XGB_MAX_DEPTH`, `XGB_ETA` | 100, 6, 0.3 |
| `XGB_THRESHOLD_BALANCED` / `_IMBALANCED` | 0.5 / 0.39 |
| `AE_EPOCHS_BALANCED` / `_PAYSIM` | 100 / 50 |
| `AE_LATENT_BALANCED` / `_PAYSIM` | 8 / 4 |
| `GRU_EPOCHS_BALANCED` / `_PAYSIM` | 100 / 100 |
| `GRU_LEARNING_RATE_BALANCED` / `_PAYSIM` | 1e-2 / 3e-3 |
| `GRU_POSITIVE_WEIGHT_BALANCED` / `_PAYSIM` | 1 / 10 |
| `AE_BATCH_SIZE`, `GRU_BATCH_SIZE` | 2048 |

## Project structure

| File | Purpose |
|---|---|
| `src/main.cpp` | Runs the pipeline on both datasets |
| `Pipeline` | Loads the data, splits it, trains and evaluates the enabled models |
| `DataPreprocessor` | Parses the CSV rows of each dataset |
| `DatasetSplitter` | Stratified train/validation/test split |
| `FeatureScaler` | Signed log1p + min-max scaling, conversion to tensors |
| `RandomForest`, `XGBoost` | Conventional models (training, predictions, scores) |
| `Autoencoder`, `AutoencoderTrainer`, `AutoencoderInference` | Autoencoder model, training loop, reconstruction-error scores |
| `GruClassifier`, `ClassifierTrainer`, `ClassifierInference` | GRU classifier, training loop, fraud scores |
| `Metrics` | Confusion matrix, precision, recall, F1 |
| `RankingMetrics` | ROC-AUC, PR-AUC, curves, threshold selection |
| `DataReporter`, `ResultWriter` | Console output and CSV export |
| `include/Config.h` | All paths, hyperparameters and run flags |

## Reproducibility

- The split uses a fixed seed (42), and `torch::manual_seed` is set before each LibTorch model is created.
- On the author's machine, repeated runs gave identical results, including the GPU training of the AE and GRU.
- All results come from a single seed.

## Limitations

- Results are from a single random seed.
- The split is random, not temporal; in a real system a model is trained on past transactions and applied to future ones.
- The GRU reads the features of one transaction as a sequence; the data has no real time order between them. Using sequences of an account's transactions is left for future work.
- PaySim is a simulated dataset. Its description notes that fraudulent transactions are cancelled by the simulator, which affects the balance columns; the models here use these columns, so the absolute PaySim results may be optimistic. All models use the same inputs, so the comparison between them is not affected.
- Random Forest runs on the CPU while the other models run on the GPU, so training times are not directly comparable.
