
cmake_minimum_required(VERSION 3.16)

project(GloveDetectionPart2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# OpenCV
find_package(OpenCV REQUIRED)

# ONNX Runtime SDK
set(
    ONNXRUNTIME_ROOT
    "/home/akash/onnxruntime-linux-x64-1.22.0"
    CACHE PATH "ONNX Runtime SDK location"
)

if(NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "ONNX Runtime C++ header not found")
endif()

find_library(
    ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    PATHS "${ONNXRUNTIME_ROOT}/lib"
    NO_DEFAULT_PATH
    REQUIRED
)

# C++ executable
add_executable(part2 part2_program.cpp)

target_include_directories(part2 PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    "${ONNXRUNTIME_ROOT}/include"
)

target_link_libraries(part2 PRIVATE
    ${OpenCV_LIBS}
    "${ONNXRUNTIME_LIBRARY}"
)

# Find ONNX Runtime shared library when running
set_target_properties(part2 PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib"
)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "ONNX Runtime SDK: ${ONNXRUNTIME_ROOT}")
