cmake_minimum_required(VERSION 3.20)

project(FraudDetectionProject)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# XGBoost'un kurulu olduğu klasör
list(APPEND CMAKE_PREFIX_PATH "C:/Libraries/xgboost-install-gpu")

add_executable(FraudDetectionProject
        src/main.cpp
        include/Config.h
        include/Pipeline.h
        include/DataReporter.h
        include/DataPreprocessor.h
        include/DatasetSplitter.h
        include/Metrics.h
        include/RandomForest.h
        include/XGBoost.h
        src/Pipeline.cpp
        src/DataReporter.cpp
        src/DataPreprocessor.cpp
        src/DatasetSplitter.cpp
        src/Metrics.cpp
        src/RandomForest.cpp
        src/XGBoost.cpp
)

target_include_directories(FraudDetectionProject PRIVATE include)

# OpenCV
find_package(OpenCV REQUIRED COMPONENTS core ml)

target_include_directories(FraudDetectionProject PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(FraudDetectionProject PRIVATE ${OpenCV_LIBS})

# XGBoost
find_package(xgboost REQUIRED CONFIG)

target_link_libraries(FraudDetectionProject PRIVATE xgboost::xgboost)

# xgboost.dll dosyasını executable'ın yanına otomatik kopyala
add_custom_command(
        TARGET FraudDetectionProject
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "C:/Libraries/xgboost-install-gpu/bin/xgboost.dll"
        $<TARGET_FILE_DIR:FraudDetectionProject>
)