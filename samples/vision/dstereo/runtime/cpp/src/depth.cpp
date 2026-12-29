// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0

#include "depth.hpp"

#include <cmath>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace ds {

void validate(Number fx, Number baseline) {
  // Depth conversion requires both focal length and baseline to be finite positive numbers.
  if (bool(fx) != bool(baseline) ||
      (fx && (!std::isfinite(*fx) || !std::isfinite(*baseline) || *fx <= 0 ||
              *baseline <= 0))) {
    throw std::invalid_argument(
        "Expected finite positive fx and baseline together");
  }
}

Pair DStereoEstimator::preprocess(const cv::Mat &left,
                                  const cv::Mat &right) const {
  // Validate that both views are matching non-empty 3-channel uint8 BGR frames.
  if (left.empty() || left.size() != right.size() || left.type() != CV_8UC3 ||
      right.type() != CV_8UC3) {
    throw std::invalid_argument("Expected matching uint8 BGR images");
  }

  // Stretch both rectified frames to the model input geometry with bilinear resize.
  Pair prepared{{}, {}, left.size()};
  cv::resize(left, prepared.left, spec.input, 0, 0, cv::INTER_LINEAR);
  cv::resize(right, prepared.right, spec.input, 0, 0, cv::INTER_LINEAR);
  return prepared;
}

Result DStereoEstimator::postprocess(const Heads &heads, cv::Size original,
                                     Number fx, Number baseline) {
  validate(fx, baseline);
  if (heads.empty() || heads.size() > 2 || original.width <= 0 ||
      original.height <= 0) {
    throw std::invalid_argument("Invalid geometry");
  }
  for (const auto &head : heads) {
    if (head.empty() || head.type() != CV_32F || !cv::checkRange(head)) {
      throw std::invalid_argument("Invalid float output");
    }
  }

  // Step 1: Decode disparity plane (v3.1 direct head vs. v2.4/v2.7 9-channel fusion).
  cv::Mat disparity;
  if (heads.size() == 1) {
    disparity = heads[0].clone();
  } else {
    const auto &coarse_disp = heads[0];
    const auto &spx_weights = heads[1];
    if (coarse_disp.rows % 9 || spx_weights.rows != coarse_disp.rows * 4 ||
        spx_weights.cols != coarse_disp.cols * 4) {
      throw std::invalid_argument("Invalid stereo pyramid");
    }

    // Weighted 4x convex upsampling across all 9 coarse disparity candidates.
    disparity = cv::Mat::zeros(spx_weights.rows / 9, spx_weights.cols, CV_32F);
    for (int channel = 0; channel < 9; ++channel) {
      for (int y = 0; y < disparity.rows; ++y) {
        auto *dst_row = disparity.ptr<float>(y);
        const auto *disp_row =
            coarse_disp.ptr<float>((channel * disparity.rows + y) / 4);
        const auto *weight_row =
            spx_weights.ptr<float>(channel * disparity.rows + y);
        for (int x = 0; x < disparity.cols; ++x) {
          dst_row[x] += disp_row[x / 4] * weight_row[x];
        }
      }
    }
  }

  if (!cv::checkRange(disparity)) {
    throw std::invalid_argument("Invalid fusion");
  }

  // Step 2: Clamp negative disparities to zero and restore original image scale.
  cv::max(disparity, 0, disparity);
  if (original != disparity.size()) {
    const double width_scale = double(original.width) / disparity.cols;
    cv::resize(disparity, disparity, original, 0, 0, cv::INTER_LINEAR);
    disparity *= width_scale;
  }

  // Step 3: Optionally convert positive disparities to metric depth (Z = fx * B / d).
  cv::Mat depth;
  if (fx) {
    depth = cv::Mat::zeros(original, CV_32F);
    for (int y = 0; y < disparity.rows; ++y) {
      for (int x = 0; x < disparity.cols; ++x) {
        const float disp_val = disparity.at<float>(y, x);
        if (disp_val > 0) {
          depth.at<float>(y, x) = (*fx) * (*baseline) / disp_val;
        }
      }
    }
  }

  if (!cv::checkRange(disparity) || (!depth.empty() && !cv::checkRange(depth))) {
    throw std::overflow_error("Invalid restored result");
  }
  return {disparity, depth};
}

Result DStereoEstimator::predict(const cv::Mat &left, const cv::Mat &right,
                                 Number fx, Number baseline) {
  validate(fx, baseline);
  auto prepared = preprocess(left, right);
  auto heads = infer(prepared);
  return postprocess(heads, prepared.original, fx, baseline);
}

} // namespace ds
