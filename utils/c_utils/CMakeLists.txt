# Copyright (c) 2026, D-Robotics.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.18)

if(NOT TARGET rdk_c_utils_headers)
  add_library(rdk_c_utils_headers INTERFACE)
  target_include_directories(rdk_c_utils_headers INTERFACE
      "${CMAKE_CURRENT_SOURCE_DIR}"
      "${CMAKE_CURRENT_SOURCE_DIR}/inc"
  )
  target_compile_features(rdk_c_utils_headers INTERFACE cxx_std_17)
endif()

if(NOT TARGET rdk_platform_identity)
  add_library(rdk_platform_identity STATIC
      "${CMAKE_CURRENT_SOURCE_DIR}/platform_identity.cc"
  )
  target_include_directories(rdk_platform_identity PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_compile_features(rdk_platform_identity PUBLIC cxx_std_17)
endif()

option(RDK_C_UTILS_BUILD_VISION "Build optional OpenCV-backed c_utils vision helpers" OFF)
if(RDK_C_UTILS_BUILD_VISION AND NOT TARGET rdk_c_utils_vision)
  find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
  find_path(NLOHMANN_JSON_INCLUDE nlohmann/json.hpp REQUIRED)
  add_library(rdk_c_utils_vision STATIC
      "${CMAKE_CURRENT_SOURCE_DIR}/src/file_io.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/nn_math.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/preprocess.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/postprocess.cpp"
      "${CMAKE_CURRENT_SOURCE_DIR}/src/visualize.cpp"
  )
  target_link_libraries(rdk_c_utils_vision PUBLIC rdk_c_utils_headers ${OpenCV_LIBS})
  target_include_directories(rdk_c_utils_vision PUBLIC
      ${OpenCV_INCLUDE_DIRS}
      "${NLOHMANN_JSON_INCLUDE}"
  )
endif()
