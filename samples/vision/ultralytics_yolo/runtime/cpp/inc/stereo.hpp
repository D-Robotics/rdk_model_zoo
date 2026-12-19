// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace stereo {

// Keep both views in one six-channel image through both resizes. OpenCV's
// three-channel fast path can round differently from the upstream transform.
inline std::array<cv::Mat, 2> canvases(const cv::Mat &left, const cv::Mat &right,
                                       bool siamese = false) {
  if (left.empty() || left.type() != CV_8UC3 || right.type() != CV_8UC3 ||
      left.size() != right.size()) {
    throw std::invalid_argument("Expected equal-size BGR stereo views");
  }
  constexpr int width = 1248, height = 384;
  cv::Mat views[] = {left, right};
  cv::Mat pair;

  const double ratio = double(width) / std::max(left.cols, left.rows);
  auto initial = [ratio](int dim) {
    return std::min(1248, static_cast<int>(std::ceil(dim * ratio)));
  };
  if (siamese && ratio != 1.) {
    for (auto &view : views)
      cv::resize(view, view, {initial(left.cols), initial(left.rows)}, 0, 0, cv::INTER_LINEAR);
  }
  cv::merge(views, 2, pair);
  if (!siamese && ratio != 1.) {
    cv::resize(pair, pair, {initial(left.cols), initial(left.rows)}, 0, 0, cv::INTER_LINEAR);
  }
  const double scale = std::min({double(height) / pair.rows, double(width) / pair.cols, 1.});
  const cv::Size size(static_cast<int>(std::nearbyint(pair.cols * scale)),
                      static_cast<int>(std::nearbyint(pair.rows * scale)));
  if (size.empty()) throw std::invalid_argument("Stereo aspect ratio out of range");
  if (size != pair.size()) cv::resize(pair, pair, size, 0, 0, cv::INTER_LINEAR);
  const cv::Rect roi((width - size.width) / 2, (height - size.height) / 2, size.width, size.height);
  std::array<cv::Mat, 2> output, inner;
  for (int i = 0; i < 2; ++i) {
    output[i] = cv::Mat(height, width, CV_8UC3, cv::Scalar::all(114));
    inner[i] = output[i](roi);
  }
  const int map[] = {0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5};
  cv::mixChannels(&pair, 1, inner.data(), 2, map, 6);
  return output;
}
}  // namespace stereo
