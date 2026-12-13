cmake_minimum_required(VERSION 3.20)
project(FetalECG_CPP VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile commands for IDE / tooling
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(fetal_ecg
    main.cpp
    data/DataReader.cpp
    filters/Preprocessor.cpp
    adaptive/LMSFilter.cpp
    adaptive/RLSFilter.cpp
    detector/QRSDetector.cpp
    metrics/Metrics.cpp
    experiments/ExperimentRunner.cpp
)

target_include_directories(fetal_ecg PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

if (MSVC)
    target_compile_options(fetal_ecg PRIVATE /W4 /utf-8 /O2)
    target_compile_definitions(fetal_ecg PRIVATE _USE_MATH_DEFINES NOMINMAX)
else()
    target_compile_options(fetal_ecg PRIVATE -Wall -Wextra -Wpedantic -O2)
endif()
