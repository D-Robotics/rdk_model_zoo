// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "yolo.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace yolo {
inline std::array<int, 3> pyramid_indices(const std::vector<OutputShape>& shapes,
                                          int channels) {
  std::array<int, 3> order{-1, -1, -1};
  if (shapes.size() != 3 || (channels != 256 && channels != 384))
    throw std::invalid_argument("Expected three RT-DETR-L/X encoder levels");
  for (int i = 0; i < 3; ++i) {
    const auto& s = shapes[i];
    int k = s.h == 80 ? 0 : s.h == 40 ? 1 : s.h == 20 ? 2 : -1;
    if (k < 0 || order[k] != -1 || s.h != s.w || s.c != channels)
      throw std::invalid_argument("Invalid RT-DETR pyramid");
    order[k] = i;
  }
  return order;
}

inline YoloDetect::Result decode_queries(const float* q, int width, int height,
                                          float threshold) {
  if (!q || width <= 0 || height <= 0 || !(threshold >= 0 && threshold <= 1))
    throw std::invalid_argument("Invalid RT-DETR image or threshold");
  std::vector<int> ids;
  for (int i = 0; i < 300; ++i) {
    for (int k = 0; k < 84; ++k) {
      float v = q[i * 84 + k];
      if (!std::isfinite(v) || (k >= 4 && (v < 0 || v > 1)))
        throw std::invalid_argument("Invalid RT-DETR query");
      if (k >= 4 && v > threshold) ids.push_back(i * 84 + k);
    }
  }
  // Global query/class top-300. Preserve flattened order for equal scores.
  auto end = ids.begin() + std::min<size_t>(300, ids.size());
  std::partial_sort(ids.begin(), end, ids.end(), [q](int a, int b) {
    return q[a] == q[b] ? a < b : q[a] > q[b];
  });
  YoloDetect::Result result;
  for (auto it = ids.begin(); it != end; ++it) {
    const float* box = q + (*it / 84) * 84;
    const auto x = [width](float v) { return std::clamp(v * width, 0.f, float(width)); };
    const auto y = [height](float v) { return std::clamp(v * height, 0.f, float(height)); };
    result.detections.push_back({*it % 84 - 4, q[*it], x(box[0] - box[2] / 2),
        y(box[1] - box[3] / 2), x(box[0] + box[2] / 2), y(box[1] + box[3] / 2)});
  }
  return result;
}
}  // namespace yolo
