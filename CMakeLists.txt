cmake_minimum_required(VERSION 3.20)

project(FraudDetectionProject)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Package paths
list(APPEND CMAKE_PREFIX_PATH "C:/Libraries/xgboost-install-gpu")
list(APPEND CMAKE_PREFIX_PATH "C:/Libraries/libtorch")

add_executable(FraudDetectionProject
    src/main.cpp

    include/Config.h
    include/Pipeline.h
    include/DataReporter.h
    include/DataPreprocessor.h
    include/DatasetSplitter.h
    include/FeatureScaler.h
    include/Metrics.h
    include/RandomForest.h
    include/XGBoost.h
    include/RankingMetrics.h
    include/AnomalyModel.h
    include/Autoencoder.h
    include/AutoencoderTrainer.h
    include/AutoencoderInference.h
    include/GruClassifier.h
    include/ClassifierInference.h
    include/ClassifierTrainer.h

    src/Pipeline.cpp
    src/DataReporter.cpp
    src/DataPreprocessor.cpp
    src/DatasetSplitter.cpp
    src/Metrics.cpp
    src/RandomForest.cpp
    src/XGBoost.cpp
    src/RankingMetrics.cpp
    src/FeatureScaler.cpp
    src/Autoencoder.cpp
    src/AutoencoderTrainer.cpp
    src/AutoencoderInference.cpp
    src/GruClassifier.cpp
    src/ClassifierInference.cpp
    src/ClassifierTrainer.cpp
        include/ResultWriter.h
        src/ResultWriter.cpp
)
target_include_directories(FraudDetectionProject PRIVATE include)

# OpenCV
find_package(OpenCV REQUIRED COMPONENTS core ml)
target_include_directories(FraudDetectionProject PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(FraudDetectionProject PRIVATE ${OpenCV_LIBS})

# XGBoost
find_package(xgboost REQUIRED CONFIG)
target_link_libraries(FraudDetectionProject PRIVATE xgboost::xgboost)
# Copy XGBoost DLL
add_custom_command(
    TARGET FraudDetectionProject
    POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "C:/Libraries/xgboost-install-gpu/bin/xgboost.dll"
        $<TARGET_FILE_DIR:FraudDetectionProject>
)

# LibTorch
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
target_link_libraries(FraudDetectionProject PRIVATE "${TORCH_LIBRARIES}")
if(MSVC)
    target_compile_options(FraudDetectionProject PRIVATE /bigobj)
endif()

# Copy LibTorch DLLs
file(GLOB TORCH_DLLS "${TORCH_INSTALL_PREFIX}/lib/*.dll")
add_custom_command(
        TARGET FraudDetectionProject
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${TORCH_DLLS}
        $<TARGET_FILE_DIR:FraudDetectionProject>
)