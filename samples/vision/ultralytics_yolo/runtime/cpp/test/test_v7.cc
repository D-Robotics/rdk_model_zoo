// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "v5_v7.hpp"
int main() {
  yolo::YoloDetect::RawResult raw;
  raw.source_rows = 320;
  raw.source_cols = 1280;
  raw.outputs.resize(3);
  for (int i = 0; i < 3; ++i) {
    raw.output_order[i] = 2 - i;
    raw.outputs[2 - i].assign((80 >> i) * (80 >> i) * 255, -100.f);
  }
  auto& p = raw.outputs[2];
  std::fill_n(p.begin(), 5, 0.f);
  p[7] = 0;
  auto result = yolo::decode_v7(raw, .2f, .7f, 100);
  if (result.detections.size() != 1) return 1;
  const auto& b = result.detections[0];
  if (b.class_id != 2 || b.score != .25f || b.x1 != 0 || b.y1 != 0 ||
      b.x2 != 18 || b.y2 != 5.25f) return 2;
  p[85 + 4] = p[85 + 5] = 2.f;
  if (yolo::decode_v7(raw, .2f, .7f, 1).detections.at(0).class_id != 0) return 3;
  raw.outputs.front().pop_back();
  try {
    yolo::decode_v7(raw, .2f, .7f, 100);
  } catch (const std::invalid_argument&) {
    return 0;
  }
  return 4;
}
