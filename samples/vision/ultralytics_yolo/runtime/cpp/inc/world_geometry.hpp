// Copyright (c) 2026, D-Robotics.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <stdexcept>
#include "yolo.hpp"

namespace yolo {

// Match runtime/python/detect.py: truncate both dimensions in double
// precision, then invert the actual integer resize on each axis.
struct WorldLetterbox {
  int width;
  int height;
  ImageTransform transform;
};

inline WorldLetterbox world_letterbox(int rows, int cols, int input_h, int input_w) {
  if (rows <= 0 || cols <= 0 || input_h <= 0 || input_w <= 0)
    throw std::invalid_argument("World letterbox dimensions must be positive");
  const double scale = std::min(static_cast<double>(input_h) / rows,
                                static_cast<double>(input_w) / cols);
  WorldLetterbox result{};
  result.width = static_cast<int>(std::clamp(cols * scale, 1.0, static_cast<double>(input_w)));
  result.height = static_cast<int>(std::clamp(rows * scale, 1.0, static_cast<double>(input_h)));
  result.transform.scale_x = static_cast<float>(result.width) / cols;
  result.transform.scale_y = static_cast<float>(result.height) / rows;
  result.transform.shift_x = (input_w - result.width) / 2;
  result.transform.shift_y = (input_h - result.height) / 2;
  return result;
}

}  // namespace yolo
