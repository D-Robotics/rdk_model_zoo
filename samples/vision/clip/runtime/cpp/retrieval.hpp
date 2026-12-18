// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace retrieval {
inline std::vector<float> prepare(const cv::Mat& image) {
  if (image.empty() || image.type() != CV_8UC3)
    throw std::invalid_argument("Expected an 8-bit BGR image");
  const int side = std::min(image.cols, image.rows);
  const int w = cvRound(image.cols * 224.0 / side);
  const int h = cvRound(image.rows * 224.0 / side);
  cv::Mat resized;
  cv::resize(image, resized, {w, h}, 0, 0, cv::INTER_CUBIC);
  const cv::Mat crop = resized(cv::Rect((w - 224) / 2, (h - 224) / 2, 224, 224));
  std::vector<float> result(3 * 224 * 224);
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < 224; ++y)
      for (int x = 0; x < 224; ++x)
        result[(c * 224 + y) * 224 + x] = crop.at<cv::Vec3b>(y, x)[2 - c] / 255.f;
  return result;
}

inline std::vector<int> rank(const float* embedding, const cv::Mat& gallery) {
  if (!embedding || gallery.cols != 512 || gallery.rows < 10 || gallery.type() != CV_32F)
    throw std::invalid_argument("Invalid retrieval inputs");
  cv::Mat query(512, 1, CV_32F);
  const double length = std::sqrt(std::inner_product(embedding, embedding + 512, embedding, 0.0));
  if (!std::isfinite(length) || length < 1e-10) throw std::runtime_error("Invalid query norm");
  for (int k = 0; k < 512; ++k) query.at<float>(k) = embedding[k] / length;
  cv::Mat similarities = gallery * query;
  if (!cv::checkRange(similarities)) throw std::runtime_error("Nonfinite cosine scores");
  std::vector<int> order(gallery.rows);
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + 10, order.end(), [&](int a, int b) {
    const float x = similarities.at<float>(a), y = similarities.at<float>(b);
    return x == y ? a < b : x > y;
  });
  order.resize(10);
  return order;
}
}  // namespace retrieval
