// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>
namespace pose {
using Box = std::array<double, 4>;
struct Spec {
  std::string target, variant;
  cv::Size input;
  int points;
};
Spec profile(const std::string &target, const std::string &variant);
struct Context {
  double scale, left, top;
};
// One owned packed NV12 matrix or separate Y and interleaved UV byte matrices.
struct Prepared {
  std::vector<cv::Mat> planes;
  Context context;
};
using Heads = std::array<cv::Mat, 2>; // Owned K x 2W and K x 2H float32 logits.
using Result = std::vector<cv::Vec3f>; // Original x,y and minimum peak logit.
class RTMPose {
  struct Impl;
  std::unique_ptr<Impl> impl;
  Spec spec;

public:
  // One synchronous worker per session. All stage results outlive the session.
  RTMPose(const std::string &path, const std::string &target,
          const std::string &variant);
  ~RTMPose();
  Prepared preprocess(const cv::Mat &bgr, std::optional<Box> box = {}) const;
  Heads infer(const Prepared &input);
  Result postprocess(const Heads &raw, const Context &context) const;
  Result predict(const cv::Mat &bgr, std::optional<Box> box = {});
};
} // namespace pose
