cmake_minimum_required(VERSION 3.20)

project(FraudDetectionProject)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(FraudDetectionProject
        src/main.cpp
        include/DataLoader.h
        include/DataReporter.h
        include/DataPreprocessor.h
        include/DatasetSplitter.h
        include/Metrics.h
        include/RandomForest.h
        src/DataLoader.cpp
        src/DataReporter.cpp
        src/DataPreprocessor.cpp
        src/DatasetSplitter.cpp
        src/Metrics.cpp
        src/RandomForest.cpp
)

target_include_directories(FraudDetectionProject PRIVATE include)

find_package(OpenCV REQUIRED COMPONENTS core ml)

target_include_directories(FraudDetectionProject PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(FraudDetectionProject PRIVATE ${OpenCV_LIBS})
