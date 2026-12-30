cmake_minimum_required(VERSION 3.16)
project(ncnn_yolov5_test CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# User provides path to ncnn via -DNCNN_DIR=...
if(NOT DEFINED NCNN_DIR)
    # default to project-bundled prebuilt
    set(NCNN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../ncnn-20260526-windows-vs2022-shared/x64")
endif()
set(NCNN_INCLUDE "${NCNN_DIR}/include")
set(NCNN_LIBDIR  "${NCNN_DIR}/lib")

add_executable(ncnn_test_yolov5 ../scripts/ncnn_test_yolov5.cpp)
target_include_directories(ncnn_test_yolov5 PRIVATE "${NCNN_INCLUDE}")
target_link_directories(ncnn_test_yolov5 PRIVATE "${NCNN_LIBDIR}")
target_link_libraries(ncnn_test_yolov5 PRIVATE ncnn)
