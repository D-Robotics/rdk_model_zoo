// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

namespace hand {
struct Config {
  double score = .5, nms = .3, presence = .5;
  int limit = 2;
  void validate() const;
};
/// Clockwise radians and source pixels. Matrix maps crop pixels back to the
/// source.
struct ROI {
  double cx, cy, size, rotation;
  cv::Matx23d matrix() const;
};
struct Letterbox {
  double scale, left, top;
};
template <class Context> struct Prepared {
  cv::Mat nv12;
  Context context;
};
/// Owned float32 heads in logical order (independent of SDK output order).
using Raw = std::vector<std::vector<float>>;
struct Hand {
  double flag, right;
  std::vector<cv::Point3d> landmarks;
  std::string label() const { return right >= .5 ? "Right" : "Left"; }
};
/// Serial graph with RAII-owned SDK buffers. Use one instance per thread.
class Graph {
  struct Impl;
  std::unique_ptr<Impl> impl;

protected:
  Graph(const std::string &path, int size);
  ~Graph();

public:
  /// Upload packed CV_8U NV12 (split during upload on UCP) and run once.
  Raw infer(const cv::Mat &nv12);
};
class PalmDetector : public Graph {
public:
  explicit PalmDetector(const std::string &path) : Graph(path, 192) {}
  /// CV_8UC3 BGR to letterboxed NV12 and scale/offset context.
  Prepared<Letterbox> preprocess(const cv::Mat &image) const;
  /// Decode 2016 x 18 offsets and 2016 logits into ordered squares.
  std::vector<ROI> postprocess(const Raw &raw, Letterbox context,
                               Config config = {}) const;
  std::vector<ROI> predict(const cv::Mat &image, Config config = {});
};
class HandLandmark : public Graph {
public:
  explicit HandLandmark(const std::string &path) : Graph(path, 224) {}
  /// Sample a rotated ROI, defaulting to the entire CV_8UC3 image.
  Prepared<ROI> preprocess(const cv::Mat &image,
                           std::optional<ROI> roi = {}) const;
  /// Project 63 values, presence and right-hand probability.
  std::optional<Hand> postprocess(const Raw &raw, ROI roi,
                                  Config config = {}) const;
  std::optional<Hand> predict(const cv::Mat &image, std::optional<ROI> roi = {},
                              Config config = {});
};
class HandPipeline {
  std::unique_ptr<PalmDetector> palm;
  HandLandmark landmark;

public:
  /// An empty palm path enables crop-only mode.
  HandPipeline(const std::string &palm_path, const std::string &landmark_path);
  std::vector<Hand> predict(const cv::Mat &image, Config config = {});
};
} // namespace hand
