# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.16)
project(yolov5_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)
set(YOLOV5_TARGET "x5" CACHE STRING "Explicit runtime target: x5, s100, s100p or s600")
set_property(CACHE YOLOV5_TARGET PROPERTY STRINGS x5 s100 s100p s600)
set(DNN_INCLUDE_DIRS "/usr/hobot/include;/usr/include/hobot/dnn;/usr/include/hobot" CACHE STRING "DNN SDK include roots")
set(DNN_LIBRARY_DIR "/usr/hobot/lib" CACHE PATH "DNN SDK library root")

# main constructs the selected model, cli owns options and results, and
# segmentation reuses the shared task SDK backend.
add_executable(yolov5_cpp src/main.cpp src/cli.cpp src/detect.cpp src/segment.cpp src/segment_cli.cpp
    ../../../ultralytics_yolo/runtime/cpp/src/backend.cpp)
target_include_directories(yolov5_cpp PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/inc"
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../ultralytics_yolo/runtime/cpp/inc")
target_compile_options(yolov5_cpp PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(yolov5_cpp PRIVATE Threads::Threads)

if(YOLOV5_TARGET STREQUAL "x5")
  # The compiled target identity lets the binary refuse a mismatching --target.
  target_compile_definitions(yolov5_cpp PRIVATE YOLOV5_TARGET_X5=1 YOLOV5_TARGET_NAME="x5")
  find_package(OpenCV REQUIRED)
  target_include_directories(yolov5_cpp PRIVATE ${OpenCV_INCLUDE_DIRS} ${DNN_INCLUDE_DIRS})
  target_link_directories(yolov5_cpp PRIVATE "${DNN_LIBRARY_DIR}")
  target_link_libraries(yolov5_cpp PRIVATE dnn ${OpenCV_LIBS})
elseif(YOLOV5_TARGET STREQUAL "s100" OR YOLOV5_TARGET STREQUAL "s100p" OR YOLOV5_TARGET STREQUAL "s600")
  target_compile_definitions(yolov5_cpp PRIVATE YOLOV5_TARGET_S=1 YOLOV5_TARGET_NAME="${YOLOV5_TARGET}")
  if(YOLOV5_TARGET STREQUAL "s600")
    target_compile_definitions(yolov5_cpp PRIVATE SOC_S600=1)
  elseif(YOLOV5_TARGET STREQUAL "s100")
    target_compile_definitions(yolov5_cpp PRIVATE SOC_S100=1)
  else()
    target_compile_definitions(yolov5_cpp PRIVATE SOC_S100P=1)
  endif()
  find_package(OpenCV REQUIRED)
  # The S UCP SDK installs its DNN headers under /usr/include/hobot (verified on
  # a real S100 2026-09-24: hobot/dnn/hb_dnn.h; there is no hb_dnn_ext.h), so the
  # include roots mirror the fixed S delivery's CMakeLists exactly.
  target_include_directories(yolov5_cpp PRIVATE ${OpenCV_INCLUDE_DIRS} ${DNN_INCLUDE_DIRS}
                             "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../utils/c_utils/inc")
  target_link_directories(yolov5_cpp PRIVATE "${DNN_LIBRARY_DIR}")
  target_sources(yolov5_cpp PRIVATE
                 "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../utils/c_utils/src/preprocess.cpp"
                 "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../utils/c_utils/src/postprocess.cpp"
                 "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../utils/c_utils/src/nn_math.cpp")
  target_link_libraries(yolov5_cpp PRIVATE dnn hbucp ${OpenCV_LIBS})
else()
  message(FATAL_ERROR "YOLOV5_TARGET must be x5, s100, s100p or s600")
endif()
