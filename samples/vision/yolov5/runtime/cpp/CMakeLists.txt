# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(yolov5_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(RDK_TARGET "" CACHE STRING "Explicit runtime target: x5, s100, s100p or s600")
set_property(CACHE RDK_TARGET PROPERTY STRINGS x5 s100 s100p s600)
string(STRIP "${RDK_TARGET}" RDK_TARGET)
string(TOLOWER "${RDK_TARGET}" RDK_TARGET)
# Accept the original cache key for existing build directories and scripts.
if(DEFINED YOLOV5_TARGET)
  string(STRIP "${YOLOV5_TARGET}" YOLOV5_TARGET)
  string(TOLOWER "${YOLOV5_TARGET}" YOLOV5_TARGET)
  if(NOT RDK_TARGET STREQUAL "" AND NOT RDK_TARGET STREQUAL YOLOV5_TARGET)
    message(FATAL_ERROR "RDK_TARGET and YOLOV5_TARGET disagree")
  endif()
  set(RDK_TARGET "${YOLOV5_TARGET}")
endif()
if(NOT RDK_TARGET MATCHES "^(x5|s100|s100p|s600)$")
  message(FATAL_ERROR "Set -DRDK_TARGET=x5|s100|s100p|s600")
endif()

find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED)
set(DNN_INCLUDE_DIRS "/usr/hobot/include;/usr/include/hobot/dnn;/usr/include/hobot" CACHE STRING "DNN SDK include roots")
set(DNN_LIBRARY_DIR "/usr/hobot/lib" CACHE PATH "DNN SDK library root")

add_executable(yolov5_cpp src/main.cpp src/cli.cpp src/detect.cpp src/segment.cpp
    src/segment_cli.cpp src/backend.cpp)
target_include_directories(yolov5_cpp PRIVATE inc ${OpenCV_INCLUDE_DIRS} ${DNN_INCLUDE_DIRS})
target_link_directories(yolov5_cpp PRIVATE "${DNN_LIBRARY_DIR}")
target_compile_options(yolov5_cpp PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(yolov5_cpp PRIVATE Threads::Threads dnn ${OpenCV_LIBS})

if(RDK_TARGET STREQUAL "x5")
  target_compile_definitions(yolov5_cpp PRIVATE YOLOV5_TARGET_X5=1 YOLO_DNN_STACK_X5=1 YOLOV5_TARGET_NAME="x5")
else()
  target_compile_definitions(yolov5_cpp PRIVATE YOLOV5_TARGET_S=1 YOLO_DNN_STACK_UCP=1 YOLOV5_TARGET_NAME="${RDK_TARGET}")
  string(TOUPPER "${RDK_TARGET}" soc)
  target_compile_definitions(yolov5_cpp PRIVATE SOC_${soc}=1)
  set(shared_utils "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../utils/c_utils")
  target_include_directories(yolov5_cpp PRIVATE "${shared_utils}/inc")
  target_sources(yolov5_cpp PRIVATE "${shared_utils}/src/preprocess.cpp"
                 "${shared_utils}/src/postprocess.cpp" "${shared_utils}/src/nn_math.cpp")
  target_link_libraries(yolov5_cpp PRIVATE hbucp)
endif()
