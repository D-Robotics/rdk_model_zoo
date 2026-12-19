// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace rec {
constexpr int classes = 18710;
constexpr int steps = 40;
constexpr int plane = 48 * 320;

// Bayes-E may append a singleton axis to a [batch, steps, labels] graph.
inline std::vector<int> recognition_shape(int labels, int rank, bool bayes_e) {
  if (rank == 3) return {1, steps, labels};
  if (bayes_e && rank == 4) return {1, steps, labels, 1};
  throw std::runtime_error("Unexpected recognition output rank");
}

inline std::vector<float> prepare(const cv::Mat& bgr) {
  if (bgr.empty() || bgr.type() != CV_8UC3)
    throw std::invalid_argument("Expected a BGR word crop");
  const int width = static_cast<int>(std::min(320., std::ceil(48. * bgr.cols / bgr.rows)));
  cv::Mat image;
  cv::resize(bgr, image, cv::Size(width, 48));
  std::vector<float> chw(3 * plane, 0.f);
  for (int y = 0; y < 48; ++y)
    for (int x = 0; x < width; ++x)
      for (int c = 0; c < 3; ++c)
        chw[c * plane + y * 320 + x] = (image.at<cv::Vec3b>(y, x)[c] / 255.f - .5f) / .5f;
  return chw;
}

inline std::vector<float> orientation_input(const cv::Mat& bgr) {
  if (bgr.empty() || bgr.type() != CV_8UC3)
    throw std::invalid_argument("Expected a BGR word crop");
  cv::Mat image;
  cv::resize(bgr, image, cv::Size(160, 80));
  constexpr float mean[] = {.485f, .456f, .406f};
  constexpr float sigma[] = {.229f, .224f, .225f};
  std::vector<float> chw(3 * 80 * 160);
  for (int y = 0; y < 80; ++y)
    for (int x = 0; x < 160; ++x)
      for (int c = 0; c < 3; ++c)
        chw[(c * 80 + y) * 160 + x] =
            (image.at<cv::Vec3b>(y, x)[2 - c] / 255.f - mean[c]) / sigma[c];
  return chw;
}

inline std::string orientation(const float* scores) {
  if (!scores || !std::isfinite(scores[0]) || !std::isfinite(scores[1]))
    throw std::runtime_error("Invalid orientation scores");
  return scores[1] > scores[0] ? "180" : "0";
}

inline std::string decode(const float* data, size_t row, const std::vector<std::string>& tokens) {
  if (!data || tokens.size() < 3 || tokens.size() > classes || row < tokens.size())
    throw std::invalid_argument("Invalid CTC vocabulary or row stride");
  int previous = 0;
  std::string text;
  for (int t = 0; t < steps; ++t) {
    const float* scores = data + row * t;
    int best = 0;
    for (size_t k = 0; k < tokens.size(); ++k) {
      if (!std::isfinite(scores[k])) throw std::runtime_error("Nonfinite CTC score");
      if (scores[k] > scores[best]) best = k;
    }
    if (best && best != previous) text += tokens[best];
    previous = best;
  }
  return text;
}
}  // namespace rec
