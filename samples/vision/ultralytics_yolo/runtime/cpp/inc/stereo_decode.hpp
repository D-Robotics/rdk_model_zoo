// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <istream>
#include <stdexcept>
#include <vector>

namespace stereo {

// Intrinsics are in network pixels. Baseline in metres, grid in log metres.
struct Calibration {
  double fx, fy, cx, cy, baseline;
  std::array<double, 64> grid;
  // Historical Siamese predictions use the inverse letterbox transform.
  bool siamese = false;
  double scale = 1, pad_x = 0, pad_y = 0;
};

inline Calibration read_calibration(std::istream &in, bool siamese = false) {
  Calibration c{};
  in >> c.fx >> c.fy >> c.cx >> c.cy >> c.baseline;
  c.siamese = siamese;
  if (siamese) {
    in >> c.scale >> c.pad_x >> c.pad_y;
    if (c.scale <= 0 || c.pad_x < 0 || c.pad_y < 0 ||
        !std::isfinite(c.scale + c.pad_x + c.pad_y))
      throw std::invalid_argument("Invalid Siamese letterbox transform");
  } else {
    for (auto &v : c.grid) in >> v;
  }
  if (!in || c.fx <= 0 || c.fy <= 0 || c.baseline <= 0 ||
      !std::isfinite(c.fx + c.fy + c.cx + c.cy + c.baseline))
    throw std::invalid_argument("Invalid stereo calibration");
  if (in >> std::ws && !in.eof()) throw std::invalid_argument("Unexpected camera data");
  if (siamese) return c;
  for (size_t i = 0; i < c.grid.size(); ++i)
    if (!std::isfinite(c.grid[i]) || (i && c.grid[i] <= c.grid[i - 1]))
      throw std::invalid_argument("Invalid checkpoint depth grid");
  return c;
}

struct Box3D {
  int label;
  double score, x, y, z, length, width, height, yaw;
};

namespace detail {
struct Candidate {
  int index, label;
  float score, left, top, right, bottom;
};

inline bool suppress(const Candidate &a, const Candidate &b, float threshold) {
  if (a.label != b.label) return false;
  const float w = std::min(a.right, b.right) - std::max(a.left, b.left);
  const float h = std::min(a.bottom, b.bottom) - std::max(a.top, b.top);
  if (w <= 0 || h <= 0) return false;
  const float areas = (a.right - a.left) * (a.bottom - a.top) +
                      (b.right - b.left) * (b.bottom - b.top);
  return w * h > threshold * (areas - w * h);
}
}  // namespace detail

inline std::vector<Box3D> decode(const float *raw, size_t count, const Calibration &c,
                                 float confidence = 0.001f, float iou = 0.7f) {
  constexpr int anchors = 9828;
  if (!raw || count != (c.siamese ? 14 : 84) * anchors || !(confidence >= 0 && confidence <= 1) ||
      !(iou >= 0 && iou <= 1))
    throw std::invalid_argument("Invalid S3D tensor or thresholds");
  std::vector<detail::Candidate> candidates, kept;
  for (int i = 0; i < anchors; ++i) {
    auto at = [&](int ch) { return raw[ch * anchors + i]; };
    int label = at(5) > at(4) ? 1 : 0;
    if (at(6) > at(4 + label)) label = 2;
    if (at(4 + label) <= confidence) continue;
    candidates.push_back({i, label, at(4 + label), at(0) - at(2) / 2, at(1) - at(3) / 2,
                          at(0) + at(2) / 2, at(1) + at(3) / 2});
  }
  std::stable_sort(candidates.begin(), candidates.end(),
                   [](const detail::Candidate &a, const detail::Candidate &b) {
                     return a.score > b.score;
                   });
  for (const auto &a : candidates) {
    if (std::none_of(kept.begin(), kept.end(), [&](const detail::Candidate &b) {
          return detail::suppress(a, b, iou);
        })) kept.push_back(a);
    if (kept.size() == 100) break;
  }

  // KITTI Chen class order: Car, Pedestrian, Cyclist. Head residuals are H,W,L.
  constexpr double mean[][3] = {{1.5, 1.6, 3.9}, {1.7, .6, .8}, {1.7, .6, 1.8}};
  constexpr double sigma[][3] = {{.15, .10, .42}, {.12, .08, .20}, {.15, .10, .25}};
  constexpr double pi = 3.141592653589793;
  std::vector<Box3D> boxes;
  for (const auto &a : kept) {
    auto at = [&](int ch) -> double { return raw[ch * anchors + a.index]; };
    auto dim = [&](int d) {
      return std::max(.01, mean[a.label][d] + at(8 + d) * sigma[a.label][d]);
    };
    if (c.siamese) {
      const double disparity = 1248 * std::exp(std::max(at(7), -10.0));
      const double direct = std::exp(std::max(at(13), -10.0));
      const double z = std::sqrt(c.fx * c.baseline / disparity * direct);
      const double u = ((a.left + a.right) / 2 - c.pad_x) / c.scale;
      const double v = ((a.top + a.bottom) / 2 - c.pad_y) / c.scale;
      const double x = (u - c.cx) * z / c.fx, y = (v - c.cy) * z / c.fy;
      const double yaw = std::atan2(at(11), at(12)) + std::atan2(x, z);
      if (!std::isfinite(x + y + z + yaw) || z <= 0)
        throw std::invalid_argument("Invalid Siamese box");
      boxes.push_back({a.label, a.score, x, y, z, dim(2), dim(1), dim(0), yaw});
      continue;
    }
    double peak = at(17), total = 0, mu = 0, variance = 0;
    for (int j = 1; j < 64; ++j) peak = std::max(peak, at(17 + j));
    double weights[64];
    for (int j = 0; j < 64; ++j) {
      weights[j] = std::exp(at(17 + j) - peak);
      total += weights[j];
      mu += weights[j] * c.grid[j];
    }
    mu /= total;
    for (int j = 0; j < 64; ++j) {
      const double delta = c.grid[j] - mu;
      variance += weights[j] * delta * delta;
    }
    const double disp_var = std::exp(std::min(at(81), 20.0));
    const double direct_weight = 1 / std::max(variance / total, 1e-6);
    const double disp_weight = 1 / std::max(disp_var, 1e-6);
    const double log_z = std::log(c.fx * c.baseline / 1248) - std::max(at(7), -10.0);
    const double z = std::exp((log_z * disp_weight + std::max(mu, -10.0) * direct_weight) /
                              (disp_weight + direct_weight));
    const double x = ((a.left + a.right) / 2 + 1248 * at(82) - c.cx) * z / c.fx;
    const double y = ((a.top + a.bottom) / 2 + 384 * at(83) - c.cy) * z / c.fy;
    const int bin = at(12) > at(11) ? 1 : 0;
    double angle = bin * pi + std::atan2(at(13 + 2 * bin), at(14 + 2 * bin));
    angle += std::atan2(x, z);
    angle = std::fmod(angle + 3 * pi, 2 * pi) - pi;
    boxes.push_back({a.label, a.score * std::exp(-2.5 * std::sqrt(disp_var)), x, y, z,
                     dim(2), dim(1), dim(0), angle});
  }
  return boxes;
}
}  // namespace stereo
