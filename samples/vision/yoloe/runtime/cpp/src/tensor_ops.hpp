// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#pragma once

// Pure head discovery, NV12 packing, DFL math and checked NHWC reads.
#include "detect.hpp"
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace yoloe::detail {
constexpr int kDflBins = 16;

// Returns the index of the unique output whose shape equals (h, w, c), or -1
// when no output matches. Mirrors the detect sample behaviour of rejecting
// ambiguous layouts.
inline int find_output_by_shape(const std::vector<OutputShape>& outputs,
                                int h, int w, int c) {
  int match = -1;
  for (size_t i = 0; i < outputs.size(); ++i) {
    const OutputShape& shape = outputs[i];
    if (shape.h == h && shape.w == w && shape.c == c) {
      if (match >= 0) return -1;
      match = static_cast<int>(i);
    }
  }
  return match;
}

inline float sigmoid(float value) {
  if (value >= 0.0f) return 1.0f / (1.0f + std::exp(-value));
  const float exp_value = std::exp(value);
  return exp_value / (1.0f + exp_value);
}

// Raw-logit threshold equivalent to `sigmoid(raw) >= score_threshold`.
// Thresholds outside (0, 1) degenerate to +/- infinity, matching the
// behaviour of the released detect sample.
inline float raw_logit_threshold(float score_threshold) {
  if (score_threshold <= 0.0f) return -std::numeric_limits<float>::infinity();
  if (score_threshold >= 1.0f) return std::numeric_limits<float>::infinity();
  return -std::log(1.0f / score_threshold - 1.0f);
}

// DFL heads: softmax over 16 bins per side, then the bin-index expectation
// is the distance (numerically stabilised like the Python softmax).
inline void decode_box_dfl(const float* box64, float* ltrb4) {
  for (int side = 0; side < 4; ++side) {
    const float* bins = box64 + side * kDflBins;
    float max_value = bins[0];
    for (int j = 1; j < kDflBins; ++j) {
      if (bins[j] > max_value) max_value = bins[j];
    }
    float sum = 0.0f;
    float expectation = 0.0f;
    for (int j = 0; j < kDflBins; ++j) {
      const float weight = std::exp(bins[j] - max_value);
      sum += weight;
      expectation += weight * j;
    }
    ltrb4[side] = expectation / sum;
  }
}

// Converts per-cell distances around a grid centre to input-image corners.
inline void box_from_distances(float grid_center_x, float grid_center_y,
                               const float* ltrb4, float stride, float* x1,
                               float* y1, float* x2, float* y2) {
  *x1 = (grid_center_x - ltrb4[0]) * stride;
  *y1 = (grid_center_y - ltrb4[1]) * stride;
  *x2 = (grid_center_x + ltrb4[2]) * stride;
  *y2 = (grid_center_y + ltrb4[3]) * stride;
}

// Writes the same planes into two stride-padded tensors:
//   y_dst:  h rows of w bytes, advancing `y_stride` bytes per row.
//   uv_dst: h/2 rows of w bytes (u,v interleaved), advancing `uv_stride`
//           bytes per row.
inline void i420_to_split_nv12(const uint8_t* y, const uint8_t* u,
                               const uint8_t* v, int h, int w, uint8_t* y_dst,
                               int y_stride, uint8_t* uv_dst, int uv_stride) {
  for (int row = 0; row < h; ++row) {
    std::memcpy(y_dst + static_cast<std::ptrdiff_t>(row) * y_stride,
                y + static_cast<std::ptrdiff_t>(row) * w,
                static_cast<size_t>(w));
  }
  const int uv_h = h / 2;
  const int uv_w = w / 2;
  for (int row = 0; row < uv_h; ++row) {
    uint8_t* dst_row =
        uv_dst + static_cast<std::ptrdiff_t>(row) * uv_stride;
    const uint8_t* u_row = u + static_cast<std::ptrdiff_t>(row) * uv_w;
    const uint8_t* v_row = v + static_cast<std::ptrdiff_t>(row) * uv_w;
    for (int col = 0; col < uv_w; ++col) {
      dst_row[2 * col] = u_row[col];
      dst_row[2 * col + 1] = v_row[col];
    }
  }
}

// ---------------------------------------------------------------------------
// Stride-validated compact FLOAT32 output copies (pure, host-testable).
// ---------------------------------------------------------------------------

struct FloatOutputPlan {
  OutputShape shape;
  size_t row_bytes, cell_bytes, required_bytes;
};
inline size_t checked_span(size_t step, size_t count, size_t tail,
                           size_t limit) {
  if (tail > limit || (count && step > (limit - tail) / count))
    throw std::invalid_argument("Output strides exceed physical allocation.");
  return step * count + tail;
}
inline FloatOutputPlan nhwc_float_plan(const std::vector<int>& shape,
                                       const std::vector<size_t>& strides,
                                       size_t bytes, bool float32, bool none) {
  if (!float32 || !none || shape.size() != 4 || strides.size() != 4 ||
      shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0 || shape[3] <= 0 ||
      strides[3] != sizeof(float))
    throw std::invalid_argument(
        "Expected batch-one unquantized FLOAT32 NHWC output.");
  size_t cell = checked_span(sizeof(float), shape[3], 0, bytes);
  if (strides[2] < cell || strides[2] % sizeof(float) ||
      strides[1] % sizeof(float))
    throw std::invalid_argument("Invalid output cell/row stride.");
  size_t row = checked_span(strides[2], shape[2] - 1, cell, bytes);
  if (strides[1] < row) throw std::invalid_argument("Overlapping output rows.");
  size_t required = checked_span(strides[1], shape[1] - 1, row, bytes);
  return {{shape[1], shape[2], shape[3]}, strides[1], strides[2], required};
}
inline std::vector<float> copy_float_output(const void* data, size_t bytes,
                                            const FloatOutputPlan& plan) {
  // Revalidate even when called with a caller-constructed plan.
  auto validated =
      nhwc_float_plan({1, plan.shape.h, plan.shape.w, plan.shape.c},
                      {bytes, plan.row_bytes, plan.cell_bytes, sizeof(float)},
                      bytes, true, true);
  if (!data || validated.required_bytes != plan.required_bytes)
    throw std::invalid_argument("Invalid output buffer or plan.");
  std::vector<float> result;
  result.reserve(static_cast<size_t>(plan.shape.h) * plan.shape.w *
                 plan.shape.c);
  const auto* memory = static_cast<const unsigned char*>(data);
  for (int y = 0; y < plan.shape.h; ++y)
    for (int x = 0; x < plan.shape.w; ++x)
      for (int c = 0; c < plan.shape.c; ++c) {
        float value;
        std::memcpy(&value,
                    memory + y * plan.row_bytes + x * plan.cell_bytes +
                        c * sizeof(float),
                    sizeof(float));
        if (!std::isfinite(value))
          throw std::invalid_argument("Output contains nonfinite values.");
        result.push_back(value);
      }
  return result;
}

} // namespace yoloe::detail
