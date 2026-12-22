cmake_minimum_required(VERSION 3.16)
project(bottle_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    HINTS /opt/homebrew/include/onnxruntime /usr/local/include/onnxruntime
)
find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    HINTS /opt/homebrew/lib /usr/local/lib
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR "ONNX Runtime introuvable. Lance : brew install onnxruntime")
endif()


add_executable(bottle_infer main.cpp)
target_include_directories(bottle_infer PRIVATE ${OpenCV_INCLUDE_DIRS} ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(bottle_infer PRIVATE ${OpenCV_LIBS} ${ONNXRUNTIME_LIB})
