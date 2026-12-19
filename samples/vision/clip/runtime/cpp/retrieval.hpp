// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <string>

namespace retrieval {
struct Profile {
  int size;
  int width;
  bool normalize;
  int interpolation;
};

inline Profile profile(const std::string& name) {
  if (name == "datacomp_b32") return {224, 512, false, cv::INTER_CUBIC};
  if (name == "mobileclip_blt" || name == "mobileclip2_b") return {224, 512, false, cv::INTER_LINEAR};
  if (name == "mobileclip2_s4") return {256, 768, true, cv::INTER_LINEAR};
  if (name == "mobileclip2_l14") return {224, 768, true, cv::INTER_CUBIC};
  throw std::invalid_argument("Unknown CLIP profile");
}

inline std::vector<float> prepare(const cv::Mat& image,
                                  Profile config = profile("datacomp_b32")) {
  const int n = config.size;
  constexpr float mean[] = {0.48145466f, 0.4578275f, 0.40821073f};
  constexpr float stddev[] = {0.26862954f, 0.26130258f, 0.27577711f};
  if (image.empty() || image.type() != CV_8UC3)
    throw std::invalid_argument("Expected an 8-bit BGR image");
  const int side = std::min(image.cols, image.rows);
  const int w = cvRound(image.cols * double(n) / side);
  const int h = cvRound(image.rows * double(n) / side);
  cv::Mat resized;
  cv::resize(image, resized, {w, h}, 0, 0, config.interpolation);
  const cv::Mat crop = resized(cv::Rect((w - n) / 2, (h - n) / 2, n, n));
  std::vector<float> result(3 * n * n);
  for (int c = 0; c < 3; ++c)
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        const float value = crop.at<cv::Vec3b>(y, x)[2 - c] / 255.f;
        result[(c * n + y) * n + x] = config.normalize ? (value - mean[c]) / stddev[c] : value;
      }
  return result;
}

inline std::vector<int> rank(const float* embedding, const cv::Mat& gallery, int width = 512) {
  if (!embedding || (width != 512 && width != 768) || gallery.cols != width || gallery.rows < 10 || gallery.type() != CV_32F)
    throw std::invalid_argument("Invalid retrieval inputs");
  cv::Mat query(width, 1, CV_32F);
  const double length = std::sqrt(std::inner_product(embedding, embedding + width, embedding, 0.0));
  if (!std::isfinite(length) || length < 1e-10) throw std::runtime_error("Invalid query norm");
  for (int k = 0; k < width; ++k) query.at<float>(k) = embedding[k] / length;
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
