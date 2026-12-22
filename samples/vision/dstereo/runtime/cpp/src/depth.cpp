// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "depth.hpp"
#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace ds {
void validate(Number fx, Number baseline) {
  if (bool(fx) != bool(baseline) ||
      (fx && (!std::isfinite(*fx) || !std::isfinite(*baseline) || *fx <= 0 ||
              *baseline <= 0)))
    throw std::invalid_argument(
        "Expected finite positive fx and baseline together");
}
Pair DStereoEstimator::preprocess(const cv::Mat &left,
                                  const cv::Mat &right) const {
  if (left.empty() || left.size() != right.size() || left.type() != CV_8UC3 ||
      right.type() != CV_8UC3)
    throw std::invalid_argument("Expected matching uint8 BGR images");
  Pair p{{}, {}, left.size()};
  cv::resize(left, p.left, spec.input, 0, 0, cv::INTER_LINEAR);
  cv::resize(right, p.right, spec.input, 0, 0, cv::INTER_LINEAR);
  return p;
}
Result DStereoEstimator::postprocess(const Heads &heads, cv::Size original,
                                     Number fx, Number baseline) {
  validate(fx, baseline);
  if (heads.empty() || heads.size() > 2 || original.width <= 0 ||
      original.height <= 0)
    throw std::invalid_argument("Invalid geometry");
  for (const auto &a : heads)
    if (a.empty() || a.type() != CV_32F || !cv::checkRange(a))
      throw std::invalid_argument("Invalid float output");
  cv::Mat d;
  if (heads.size() == 1)
    d = heads[0].clone();
  else {
    auto &low = heads[0];
    auto &high = heads[1];
    if (low.rows % 9 || high.rows != low.rows * 4 || high.cols != low.cols * 4)
      throw std::invalid_argument("Invalid stereo pyramid");
    d = cv::Mat::zeros(high.rows / 9, high.cols, CV_32F);
    for (int c = 0; c < 9; c++)
      for (int y = 0; y < d.rows; y++) {
        auto *dst = d.ptr<float>(y);
        auto *a = low.ptr<float>((c * d.rows + y) / 4);
        auto *b = high.ptr<float>(c * d.rows + y);
        for (int x = 0; x < d.cols; x++)
          dst[x] += a[x / 4] * b[x];
      }
  }
  if (!cv::checkRange(d))
    throw std::invalid_argument("Invalid fusion");
  cv::max(d, 0, d);
  if (original != d.size()) {
    double scale = double(original.width) / d.cols;
    cv::resize(d, d, original, 0, 0, cv::INTER_LINEAR);
    d *= scale;
  }
  cv::Mat depth;
  if (fx) {
    depth = cv::Mat::zeros(original, CV_32F);
    for (int y = 0; y < d.rows; y++)
      for (int x = 0; x < d.cols; x++) {
        float v = d.at<float>(y, x);
        if (v > 0)
          depth.at<float>(y, x) = (*fx) * (*baseline) / v;
      }
  }
  if (!cv::checkRange(d) || (!depth.empty() && !cv::checkRange(depth)))
    throw std::overflow_error("Invalid restored result");
  return {d, depth};
}
Result DStereoEstimator::predict(const cv::Mat &left, const cv::Mat &right,
                                 Number fx, Number baseline) {
  validate(fx, baseline);
  auto pair = preprocess(left, right);
  auto heads = infer(pair);
  return postprocess(heads, pair.original, fx, baseline);
}
} // namespace ds
