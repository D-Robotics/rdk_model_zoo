// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace sam {
using Box = std::array<float, 4>;
inline cv::Size scaled(cv::Size size, int side) {
  if (size.empty()) throw std::invalid_argument("Empty image");
  const double scale = double(side) / std::max(size.height, size.width);
  cv::Size result(cvRound(size.width * scale), cvRound(size.height * scale));
  if (result.empty()) throw std::invalid_argument("Extreme aspect ratio");
  return result;
}

inline Box prompt(Box box, cv::Size size) {
  if (!(0 <= box[0] && box[0] < box[2] && box[2] <= size.width &&
        0 <= box[1] && box[1] < box[3] && box[3] <= size.height))
    throw std::invalid_argument("Expected an in-bounds XYXY box");
  const float scale = 1024.f / std::max(size.width, size.height);
  for (auto& x : box) x *= scale;
  return box;
}

inline std::vector<float> prepare(const cv::Mat& image) {
  if (image.type() != CV_8UC3) throw std::invalid_argument("Expected BGR uint8");
  const auto size = scaled(image.size(), 1024);
  cv::Mat canvas(1024, 1024, CV_8UC3, cv::Scalar::all(114));
  cv::resize(image, canvas(cv::Rect({}, size)), size, 0, 0, cv::INTER_LINEAR);
  const float mean[] = {123.675f, 116.28f, 103.53f};
  const float stddev[] = {58.395f, 57.12f, 57.375f};
  std::vector<float> values(3 * canvas.total());
  for (int c = 0; c < 3; ++c) {
    auto* dst = values.data() + c * canvas.total();
    for (size_t i = 0; i < canvas.total(); ++i)
      dst[i] = (canvas.data[i * 3 + 2 - c] - mean[c]) / stddev[c];
  }
  return values;
}

struct Mask {
  cv::Mat pixels;
  int index;
  float quality;
};

inline Mask restore(const float* masks, const float* scores, cv::Size size, bool sam2) {
  constexpr int area = 256 * 256;
  auto finite = [](float x) { return std::isfinite(x); };
  if (!std::all_of(masks, masks + 4 * area, finite) || !std::all_of(scores, scores + 4, finite))
    throw std::runtime_error("Non-finite decoder output");
  int index = 0;
  if (sam2) {
    int low = 0, high = 0;
    for (int i = 0; i < area; ++i) {
      low += masks[i] > -0.05f;
      high += masks[i] > 0.05f;
    }
    if (low && high * 100 < 98 * low)
      index = static_cast<int>(std::max_element(scores + 1, scores + 4) - scores);
  }
  cv::Mat logits(256, 256, CV_32F, const_cast<float*>(masks + index * area));
  cv::Mat resized;
  cv::resize(logits(cv::Rect({}, scaled(size, 256))), resized, size, 0, 0, cv::INTER_LINEAR);
  return {resized > 0.f, index, scores[index]};
}
}  // namespace sam
