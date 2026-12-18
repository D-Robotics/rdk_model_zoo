// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
#include "yolo.hpp"

namespace yolo {
// P5/P6 v7.0 COCO contract. Suppress in network coordinates before
// stretching back and clipping, matching yolov5/evaluator/v7_predictor.py.
inline YoloDetect::Result decode_v7(const YoloDetect::RawResult& raw,
                                    float threshold, float nms, int cap, bool tiny = false) {
  using Box = YoloDetect::Detection;
  constexpr int p5_anchors[3][6] = {{10,13,16,30,33,23}, {30,61,62,45,59,119},
                                 {116,90,156,198,373,326}};
  constexpr int p6_anchors[4][6] = {{19,27,44,40,38,94}, {96,68,86,152,180,137},
      {140,301,303,264,238,542}, {436,615,739,380,925,792}};
  constexpr int tiny_anchors[2][6] = {{10,14,23,27,37,58}, {81,82,135,169,344,319}};
  const bool p6 = raw.outputs.size() == 4;
  const auto* anchors = tiny ? tiny_anchors : p6 ? p6_anchors : p5_anchors;
  const int input_side = p6 ? 1280 : 640;
  std::vector<std::vector<Box>> groups(80);
  const int levels = tiny ? 2 : p6 ? 4 : 3;
  if (raw.outputs.size() != static_cast<size_t>(levels) || raw.source_rows <= 0 || raw.source_cols <= 0)
    throw std::invalid_argument("Invalid v7 frame");
  for (int i = 0; i < levels; ++i) {
    const int stride = (tiny ? 16 : 8) << i;
    const int grid = input_side / stride;
    const auto& data = raw.outputs.at(raw.output_order[i]);
    if (data.size() != static_cast<size_t>(grid * grid * 255) ||
        !std::all_of(data.begin(), data.end(), [](float x) { return std::isfinite(x); }))
      throw std::invalid_argument("Invalid v7 head");
    for (int a = 0; a < 3; ++a) {
      for (int j = 0; j < grid * grid; ++j) {
        const float* p = data.data() + j * 255 + a * 85;
        const float objectness = sigmoid(p[4]);
        if (objectness <= threshold) continue;
        Box b;
        b.class_id = std::max_element(p + 5, p + 85) - (p + 5);
        b.score = objectness * sigmoid(p[5 + b.class_id]);
        if (b.score <= threshold) continue;
        const float x = (2 * sigmoid(p[0]) - .5f + j % grid) * stride;
        const float y = (2 * sigmoid(p[1]) - .5f + j / grid) * stride;
        const float w = 2 * sigmoid(p[2]), h = 2 * sigmoid(p[3]);
        const float dx = .5f * w * w * anchors[i][2 * a];
        const float dy = .5f * h * h * anchors[i][2 * a + 1];
        b.x1 = x - dx;
        b.y1 = y - dy;
        b.x2 = x + dx;
        b.y2 = y + dy;
        groups[b.class_id].push_back(b);
      }
    }
  }
  YoloDetect::Result result;
  auto area = [](const Box& b) { return (b.x2 - b.x1) * (b.y2 - b.y1); };
  for (auto& group : groups) {
    std::stable_sort(group.begin(), group.end(),
                     [](const Box& a, const Box& b) { return a.score > b.score; });
    const auto start = result.detections.size();
    for (const Box& a : group) {
      bool keep = true;
      for (size_t i = start; i < result.detections.size(); ++i) {
        const Box& b = result.detections[i];
        const float w = std::min(a.x2, b.x2) - std::max(a.x1, b.x1);
        const float h = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
        const float inter = std::max(0.f, w) * std::max(0.f, h);
        if (inter / (area(a) + area(b) - inter + 1e-9f) >= nms) {
          keep = false;
          break;
        }
      }
      if (keep) result.detections.push_back(a);
    }
  }
  limit_detections(result.detections, cap);
  auto scale = [input_side](float x, int side) {
    return std::clamp(x * (static_cast<float>(side) / input_side), 0.f, static_cast<float>(side));
  };
  for (Box& b : result.detections) {
    b.x1 = scale(b.x1, raw.source_cols);
    b.x2 = scale(b.x2, raw.source_cols);
    b.y1 = scale(b.y1, raw.source_rows);
    b.y2 = scale(b.y2, raw.source_rows);
  }
  return result;
}
}  // namespace yolo
