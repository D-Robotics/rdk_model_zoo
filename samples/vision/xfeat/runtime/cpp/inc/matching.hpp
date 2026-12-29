// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <array>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace xfeat {

/// Owned uint8 NV12 planes and original frame size for coordinate recovery.
/// X5 packs Y and UV into 720×640. S boards split 480×640 Y and 240×640 UV.
struct Prepared {
  std::vector<cv::Mat> planes;
  cv::Size context;
};

/// Owned float32 (C*60)×80 matrices for features, keypoint logits and reliability.
/// Channel counts are 64, 65 and 1 in that order.
using Heads = std::array<cv::Mat, 3>;

/// Parallel rows of source (x,y) pixels, reliability-weighted scores in
/// descending order and L2-normalized 64-D descriptors. All may be empty.
struct Result {
  std::vector<cv::Point2f> keypoints;
  std::vector<float> scores;
  std::vector<std::array<float, 64>> descriptors;
};

/// Each index pair selects one keypoint from each input. Cosines, original
/// pixel pairs and RANSAC inlier flags follow that order. The 3×3 float64
/// homography maps first to second and is empty when fitting fails.
struct Matches {
  std::vector<cv::Vec2i> indices;
  std::vector<double> cosines;
  std::vector<cv::Point2f> points0, points1;
  std::vector<uchar> inliers;
  cv::Mat homography;
};

/// One synchronous graph per worker. Destruction releases the SDK buffers
/// and graph. All returned data remain valid independently of the session.
class XFeat {
  struct Impl;
  std::unique_ptr<Impl> impl;
  int limit;

public:
  /// Load a compiled graph and allocate reusable tensors.
  /// @param path Local X5 .bin or S series .hbm path.
  /// @param target Concrete board ID matching the build and local device.
  /// @param maxKpts Per-image limit in [1, 307200].
  /// @throws std::runtime_error On invalid settings, graph or SDK failure.
  XFeat(const std::string &path, const std::string &target, int maxKpts = 1024);
  ~XFeat();

  /// Encode an H×W CV_8UC3 BGR frame as NV12 and preserve its source size.
  /// @throws std::runtime_error For empty frames or an incompatible type.
  Prepared preprocess(const cv::Mat &bgr) const;

  /// Run a synchronous forward pass and copy dequantized float32 heads.
  /// @throws std::runtime_error For invalid planes or an SDK error.
  Heads infer(const Prepared &prepared);

  /// Decode the three heads into features using the same frame's source size.
  /// @throws std::runtime_error For invalid dimensions, types or nonfinite data.
  Result postprocess(const Heads &raw, cv::Size context) const;

  /// Extract up to maxKpts features from one H×W CV_8UC3 BGR frame.
  /// @throws std::runtime_error On an input, inference or decoding failure.
  Result predict(const cv::Mat &bgr);
};

/// Find mutual nearest neighbors with cosine >= minCos and fit a homography.
/// @param first Reference feature rows.
/// @param second Target feature rows.
/// @param minCos Inclusive cosine cutoff in [-1, 1].
/// @param threshold Positive RANSAC reprojection tolerance in second-image pixels.
/// @throws std::runtime_error For inconsistent feature counts or invalid thresholds.
Matches match(const Result &first, const Result &second, double minCos = .82,
              double threshold = 3.);
} // namespace xfeat
