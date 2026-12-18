// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <opencv2/imgproc.hpp>

namespace yolo {
// Compute only the stride-four prototype patch needed by this FastSAM box.
// Include a halo for bilinear interpolation. Integer scaling keeps pixel
// centers aligned with the full-frame resize, including on image edges.
inline cv::Mat proposal_mask(const cv::Mat& prototypes, const cv::Mat& coefficients,
                             cv::Size input, cv::Rect box) {
  constexpr int stride = 4;
  const int width = input.width / stride, height = input.height / stride;
  CV_Assert(width * stride == input.width && height * stride == input.height &&
            prototypes.rows == width * height && prototypes.isContinuous());
  cv::Mat result = cv::Mat::zeros(input, CV_32F);
  if (box.empty()) return result;
  CV_Assert((box & cv::Rect({}, input)) == box);
  const int x = std::max(0, box.x / stride - 1);
  const int y = std::max(0, box.y / stride - 1);
  const int right = std::min(width, (box.br().x + stride - 1) / stride + 1);
  const int bottom = std::min(height, (box.br().y + stride - 1) / stride + 1);
  const cv::Rect patch(x, y, right - x, bottom - y);
  const cv::Mat grid = prototypes.reshape(prototypes.cols, height);
  cv::Mat local = grid(patch);
  if (!local.isContinuous()) local = local.clone();
  const cv::Mat flat = local.reshape(1, patch.area()) * coefficients;
  cv::Mat probabilities, scaled;
  cv::exp(-flat.reshape(1, patch.height), probabilities);
  probabilities = 1.0 / (1.0 + probabilities);
  cv::resize(probabilities, scaled, patch.size() * stride, 0, 0, cv::INTER_LINEAR);
  scaled(box - patch.tl() * stride).copyTo(result(box));
  return result;
}
}  // namespace yolo
