// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "v5_v7.hpp"
int main() {
  yolo::YoloDetect::RawResult raw;
  raw.source_rows = 320;
  raw.source_cols = 1280;
  raw.outputs.resize(2);
  raw.outputs[0].assign(20 * 20 * 255, -40.f);
  raw.outputs[1].assign(40 * 40 * 255, -40.f);
  raw.output_order[0] = 1;
  raw.output_order[1] = 0;
  std::fill_n(raw.outputs[0].begin() + (10 * 20 + 10) * 255, 6, 0.f);
  auto tiny = yolo::decode_v7(raw, .2f, .7f, 100, true);
  if (tiny.detections.size() != 1) return 7;
  const auto& t = tiny.detections.front();
  if (t.x1 != 591 || t.y1 != 147.5f || t.x2 != 753 || t.y2 != 188.5f) return 8;
  try {
    yolo::decode_v7(raw, .2f, .7f, 100);
    return 9;
  } catch (const std::invalid_argument&) {}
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
  raw.outputs.resize(4);
  for (int i = 0; i < 4; ++i) {
    raw.output_order[i] = 3 - i;
    raw.outputs[3 - i].assign((160 >> i) * (160 >> i) * 255, -100.f);
  }
  auto first = raw.outputs.front().begin() + (10 * 20 + 10) * 255;
  std::fill_n(first, 6, 0.f);
  auto p6 = yolo::decode_v7(raw, .2f, .7f, 100);
  if (p6.detections.size() != 1) return 5;
  const auto& large = p6.detections[0];
  if (large.class_id != 0 || large.score != .25f || large.x1 != 454 ||
      large.x2 != 890 || large.y1 != 91.125f || large.y2 != 244.875f) return 6;
  raw.outputs.front().pop_back();
  try {
    yolo::decode_v7(raw, .2f, .7f, 100);
  } catch (const std::invalid_argument&) {
    return 0;
  }
  return 4;
}
