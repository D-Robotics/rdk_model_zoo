# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(ultralytics_yolo_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Keep explicit YOLO_TARGET values from existing build trees and scripts.
set(RDK_TARGET "" CACHE STRING "Board SDK to use: x5, s100, s100p or s600")
set_property(CACHE RDK_TARGET PROPERTY STRINGS x5 s100 s100p s600)
if(RDK_TARGET STREQUAL "" AND DEFINED YOLO_TARGET)
  set(RDK_TARGET "${YOLO_TARGET}")
endif()
if(NOT RDK_TARGET MATCHES "^(x5|s100|s100p|s600)$")
  message(FATAL_ERROR "Set -DRDK_TARGET=x5|s100|s100p|s600 (got '${RDK_TARGET}')")
endif()

# The board selects the SDK include roots. The private backend checks the
# resulting stack for ambiguous X5/UCP headers before compilation.
add_executable(ultralytics_yolo_cpp
    src/main.cpp
    src/cli.cpp
    src/backend.cpp
    src/detect.cpp
    src/segment.cpp
    src/pose.cpp
    src/classify.cpp
    src/obb.cpp)
target_include_directories(ultralytics_yolo_cpp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/inc"
    "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_options(ultralytics_yolo_cpp PRIVATE -Wall -Wextra)

find_package(OpenCV REQUIRED)

# X5 keeps the DNN headers under /usr/include/dnn; S-series boards keep them
# under /usr/include/hobot/dnn with the library in /usr/hobot/lib (mirrors
# the released per-task CMakeLists).
if(RDK_TARGET STREQUAL "x5")
  set(DNN_INCLUDES /usr/include/dnn)
  set(DNN_LIB_DIRS /usr/lib)
  set(DNN_LIBS dnn)
  set(DNN_HEADER /usr/include/dnn/hb_dnn.h)
else()
  set(DNN_INCLUDES /usr/include/hobot /usr/include/hobot/dnn /usr/hobot/include)
  set(DNN_LIB_DIRS /usr/hobot/lib)
  set(DNN_LIBS dnn hbucp)
  set(DNN_HEADER /usr/include/hobot/dnn/hb_dnn.h)
endif()
if(NOT EXISTS "${DNN_HEADER}")
  message(FATAL_ERROR "RDK_TARGET ${RDK_TARGET} requires the board DNN SDK header ${DNN_HEADER}")
endif()

target_include_directories(ultralytics_yolo_cpp PRIVATE ${OpenCV_INCLUDE_DIRS} ${DNN_INCLUDES})
target_link_directories(ultralytics_yolo_cpp PRIVATE ${DNN_LIB_DIRS})
target_link_libraries(ultralytics_yolo_cpp PRIVATE ${DNN_LIBS} ${OpenCV_LIBS} pthread rt dl)
