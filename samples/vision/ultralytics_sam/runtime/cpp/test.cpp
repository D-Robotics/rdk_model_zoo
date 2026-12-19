// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "prompts.hpp"
#include <limits>

int main() {
  cv::Mat image(10, 20, CV_8UC3, cv::Scalar(10, 20, 30));
  const auto x = sam::prepare(image);
  if (x.size() != 3 * 1024 * 1024 || x[0] != (30.f - 123.675f) / 58.395f ||
      x[512 * 1024] != (114.f - 123.675f) / 58.395f) return 1;
  if (sam::prompt({0, 0, 20, 10}, image.size()) != sam::Box{0, 0, 1024, 512}) return 2;
  try {
    sam::prompt({1, 0, 1, 2}, image.size());
    return 3;
  } catch (const std::invalid_argument&) {}
  constexpr int area = 256 * 256;
  std::vector<float> logits(4 * area);
  float scores[] = {1.f, .1f, .9f, .3f};
  std::fill_n(logits.begin() + 2 * area, area / 2, 1.f);
  auto mask = sam::restore(logits.data(), scores, image.size(), true);
  if (mask.index != 2 || cv::countNonZero(mask.pixels) != 200) return 4;
  if (sam::restore(logits.data(), scores, image.size(), false).index != 0) return 5;
  logits.back() = std::numeric_limits<float>::quiet_NaN();
  try {
    sam::restore(logits.data(), scores, image.size(), true);
    return 6;
  } catch (const std::runtime_error&) {}
}
