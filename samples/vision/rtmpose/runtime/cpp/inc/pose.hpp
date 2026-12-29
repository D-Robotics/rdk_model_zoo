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
/// Continuous source pixel coordinates (x1, y1, x2, y2).
using Box = std::array<double, 4>;

/// Model input size in pixels and number of keypoints per subject.
struct Spec {
  std::string target, variant;
  cv::Size input;
  int points;
};
Spec profile(const std::string &target, const std::string &variant);

/// Map a crop pixel to the source with (x, y) * scale + (left, top).
struct Context {
  double scale, left, top;
};

/// One owned packed NV12 matrix or separate Y and interleaved UV byte matrices.
struct Prepared {
  std::vector<cv::Mat> planes;
  Context context;
};

using Heads = std::array<cv::Mat, 2>; // Owned K x 2W and K x 2H float32 logits.
using Result = std::vector<cv::Vec3f>; // Original x,y and minimum peak logit.

/// One synchronous session per worker. Stage results outlive the session.
/// Destruction frees cached buffers and the graph, including on exceptions.
class RTMPose {
  struct Impl;
  std::unique_ptr<Impl> impl;
  Spec spec;

public:
  /// Load a BIN or HBM for the concrete build target and bind the selected variant.
  /// @throws std::invalid_argument for an unknown variant.
  /// @throws std::runtime_error on board, SDK or tensor mismatches.
  RTMPose(const std::string &path, const std::string &target,
          const std::string &variant);
  ~RTMPose();

  /// Warp a CV_8UC3 BGR frame or box into NV12 and retain its inverse transform.
  /// @throws std::runtime_error for an invalid frame or box.
  Prepared preprocess(const cv::Mat &bgr, std::optional<Box> box = {}) const;

  /// Upload uint8 planes and copy float32 x (K x 2W) and y (K x 2H) logits.
  /// @throws std::runtime_error on invalid planes or SDK failure.
  Heads infer(const Prepared &input);

  /// Decode matching heads and context to K float32 (x, y, score) triples.
  /// @throws std::runtime_error for invalid logits or geometry.
  Result postprocess(const Heads &raw, const Context &context) const;

  /// Estimate one pose from CV_8UC3 BGR, defaulting to the entire frame.
  /// Returns source pixels and signed minimum peak scores. Propagates stage errors.
  Result predict(const cv::Mat &bgr, std::optional<Box> box = {});
};
} // namespace pose
