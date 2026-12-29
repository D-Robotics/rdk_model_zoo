/*
 * Copyright (c) 2026, D-Robotics.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Separable antialiased bicubic resize, center crop, and BGR-to-NV12 packing
// matching Pillow 11.3.0 uint8 RGB resampling (src/libImaging/Resample.c).

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>

namespace rdk::classification {

struct FilterRow {
  int start = 0;
  std::vector<int32_t> weights;
};

// Keys bicubic kernel with a = -0.5, matching Pillow's BICUBIC filter.
inline double bicubic_weight(double x) {
  x = std::abs(x);
  if (x < 1.0) {
    return ((1.5 * x - 2.5) * x) * x + 1.0;
  }
  if (x < 2.0) {
    return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
  }
  return 0.0;
}

// Build Q22 fixed-point separable filter rows along one spatial axis.
inline std::vector<FilterRow> build_bicubic_filters(int input_len,
                                                    int output_len) {
  std::vector<FilterRow> rows(static_cast<size_t>(output_len));
  const double ratio = static_cast<double>(input_len) / output_len;
  const double support_scale = std::max(1.0, ratio);
  for (int i = 0; i < output_len; ++i) {
    const double center = (i + 0.5) * ratio;
    const int lo = std::max(0, static_cast<int>(center - 2.0 * support_scale + 0.5));
    const int hi =
        std::min(input_len, static_cast<int>(center + 2.0 * support_scale + 0.5));
    std::vector<double> coeffs;
    coeffs.reserve(static_cast<size_t>(hi - lo));
    double weight_sum = 0.0;
    for (int j = lo; j < hi; ++j) {
      const double w = bicubic_weight((j + 0.5 - center) / support_scale);
      coeffs.push_back(w);
      weight_sum += w;
    }
    rows[i].start = lo;
    rows[i].weights.reserve(coeffs.size());
    for (double w : coeffs) {
      rows[i].weights.push_back(
          static_cast<int32_t>(std::round(w / weight_sum * (1 << 22))));
    }
  }
  return rows;
}

// Resize a decoded CV_8UC3 image so its shorter edge equals shorter_edge, then
// center-crop a square patch of crop_size x crop_size while keeping channel order.
inline cv::Mat center_crop_bicubic(const cv::Mat& src, int crop_size = 224,
                                   int shorter_edge = 256) {
  if (src.empty() || src.type() != CV_8UC3) {
    throw std::runtime_error("Expected decoded uint8 three-channel image");
  }
  if (crop_size <= 0 || shorter_edge < crop_size) {
    throw std::invalid_argument(
        "Invalid crop geometry: require shorter_edge >= crop_size > 0");
  }

  const int width = src.cols <= src.rows
                        ? shorter_edge
                        : static_cast<int>(static_cast<double>(shorter_edge) *
                                           src.cols / src.rows);
  const int height = src.cols <= src.rows
                         ? static_cast<int>(static_cast<double>(shorter_edge) *
                                            src.rows / src.cols)
                         : shorter_edge;

  cv::Mat horizontal;
  if (width == src.cols) {
    horizontal = src;
  } else {
    const auto x_filters = build_bicubic_filters(src.cols, width);
    horizontal.create(src.rows, width, CV_8UC3);
    cv::parallel_for_(cv::Range(0, src.rows), [&](const cv::Range& range) {
      for (int y = range.start; y < range.end; ++y) {
        const uint8_t* src_row = src.ptr<uint8_t>(y);
        uint8_t* dst_row = horizontal.ptr<uint8_t>(y);
        for (int x = 0; x < width; ++x) {
          const FilterRow& row_filter = x_filters[x];
          for (int c = 0; c < 3; ++c) {
            int64_t acc = 1 << 21;  // Half-LSB bias for Q22 rounding.
            for (size_t k = 0; k < row_filter.weights.size(); ++k) {
              const size_t src_col =
                  static_cast<size_t>(row_filter.start) + k;
              acc += static_cast<int64_t>(src_row[3 * src_col + c]) *
                     row_filter.weights[k];
            }
            dst_row[3 * x + c] =
                static_cast<uint8_t>(std::clamp<int64_t>(acc >> 22, 0, 255));
          }
        }
      }
    });
  }

  cv::Mat resized;
  if (height == src.rows) {
    resized = horizontal;
  } else {
    const auto y_filters = build_bicubic_filters(src.rows, height);
    resized.create(height, width, CV_8UC3);
    cv::parallel_for_(cv::Range(0, height), [&](const cv::Range& range) {
      for (int y = range.start; y < range.end; ++y) {
        const FilterRow& row_filter = y_filters[y];
        uint8_t* dst_row = resized.ptr<uint8_t>(y);
        for (int x = 0; x < width * 3; ++x) {
          int64_t acc = 1 << 21;
          for (size_t k = 0; k < row_filter.weights.size(); ++k) {
            const int src_y = row_filter.start + static_cast<int>(k);
            acc += static_cast<int64_t>(horizontal.ptr<uint8_t>(src_y)[x]) *
                   row_filter.weights[k];
          }
          dst_row[x] =
              static_cast<uint8_t>(std::clamp<int64_t>(acc >> 22, 0, 255));
        }
      }
    });
  }

  // std::nearbyint uses round-to-even, matching Python's round() crop offset.
  const int left = static_cast<int>(std::nearbyint((width - crop_size) / 2.0));
  const int top = static_cast<int>(std::nearbyint((height - crop_size) / 2.0));
  return resized(cv::Rect(left, top, crop_size, crop_size)).clone();
}

// Convert an even-sized BGR crop to tightly packed NV12 bytes (Y + interleaved UV).
inline std::vector<uint8_t> bgr_to_nv12(const cv::Mat& bgr) {
  if (bgr.empty() || bgr.type() != CV_8UC3 || (bgr.cols & 1) != 0 ||
      (bgr.rows & 1) != 0) {
    throw std::invalid_argument("Expected non-empty even-sized CV_8UC3 BGR image");
  }
  cv::Mat planar;
  cv::cvtColor(bgr, planar, cv::COLOR_BGR2YUV_I420);
  const size_t pixels = bgr.total();
  std::vector<uint8_t> nv12(pixels * 3 / 2);
  std::copy(planar.data, planar.data + pixels, nv12.data());
  for (size_t i = 0; i < pixels / 4; ++i) {
    nv12[pixels + 2 * i] = planar.data[pixels + i];
    nv12[pixels + 2 * i + 1] = planar.data[pixels + pixels / 4 + i];
  }
  return nv12;
}

}  // namespace rdk::classification
