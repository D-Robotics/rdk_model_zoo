// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>
namespace xfeat {
struct Prepared {
  std::vector<cv::Mat> planes;
  cv::Size context;
};
// Owned float32 C*60 by 80 matrices in feats, keypoints, reliability order.
using Heads = std::array<cv::Mat, 3>;
struct Result {
  std::vector<cv::Point2f> keypoints;
  std::vector<float> scores;
  std::vector<std::array<float, 64>> descriptors;
};
struct Matches {
  std::vector<cv::Vec2i> indices;
  std::vector<double> cosines;
  std::vector<cv::Point2f> points0, points1;
  std::vector<uchar> inliers;
  cv::Mat homography;
};
class XFeat {
  struct Impl;
  std::unique_ptr<Impl> impl;
  int limit;

public:
  // One synchronous worker per session. Returned storage survives destruction.
  XFeat(const std::string &path, const std::string &target, int maxKpts = 1024);
  ~XFeat();
  Prepared preprocess(const cv::Mat &bgr) const;
  Heads infer(const Prepared &prepared);
  Result postprocess(const Heads &raw, cv::Size context) const;
  Result predict(const cv::Mat &bgr);
};
Matches match(const Result &first, const Result &second, double minCos = .82,
              double threshold = 3.);
} // namespace xfeat
