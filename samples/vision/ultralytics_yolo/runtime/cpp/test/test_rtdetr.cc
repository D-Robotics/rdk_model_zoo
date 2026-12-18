// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "rtdetr_decode.hpp"
#include <limits>

static void check(bool ok) {
  if (!ok) throw std::runtime_error("RT-DETR test failed");
}

template <class F>
static void rejects(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return;
  }
  check(false);
}

int main() {
  using namespace yolo;
  for (int channels : {256, 384}) {
    std::vector<OutputShape> levels{{20, 20, channels}, {80, 80, channels}, {40, 40, channels}};
    check(pyramid_indices(levels, channels) == std::array<int, 3>{1, 2, 0});
    levels[0] = levels[1];
    rejects([&] { pyramid_indices(levels, channels); });
  }
  std::vector<float> q(300 * 84);
  q[0] = q[1] = 0.5f;
  q[2] = 1.5f;
  q[3] = 0.5f;
  q[4] = 0.5f;
  q[5] = q[83] = 0.9f;
  auto result = decode_queries(q.data(), 320, 200, 0.5f);
  check(result.detections.size() == 2);
  auto d = result.detections.front();
  check(d.class_id == 1 && result.detections.back().class_id == 79);
  check(d.x1 == 0 && d.x2 == 320 && d.y1 == 50 && d.y2 == 150);
  for (int i = 0; i < 300; ++i) q[i * 84 + 4] = 0.6f;
  q.back() = 1;
  result = decode_queries(q.data(), 320, 200, 0.5f);
  check(result.detections.size() == 300 && result.detections.front().score == 1);
  for (float invalid : {-1.f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
    q.back() = invalid;
    rejects([&] { decode_queries(q.data(), 1, 1, 0); });
  }
}
