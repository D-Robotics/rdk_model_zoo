// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#ifndef RDK_MODEL_ZOO_YOLOV5_SEGMENT_HPP_
#define RDK_MODEL_ZOO_YOLOV5_SEGMENT_HPP_
#include "detect.hpp"
#include <opencv2/core/mat.hpp>
namespace yolov5 {
// COCO v7 segmentation. One instance per serial stream; stage results own their storage.
class YoloV5Segment {
 public:
  struct Config {
    std::string target, model_path;
    float score_threshold = .25F, nms_threshold = .45F;
    int max_det = 100;
  };
  struct Geometry { int left, top, width, height, source_w, source_h; };
  struct Prepared {
    Geometry geometry;
    // Compact NV12 Y and UV, 640^2 and 640^2/2 bytes.
    std::vector<uint8_t> y, uv;
  };
  struct RawResult {
    Geometry geometry;
    // F32 NHWC heads 80/40/20 x 351, then 160 x 160 x 32.
    std::array<std::vector<float>, 4> outputs;
  };
  struct Instance {
    Detection box;  // original image xyxy in pixels
    cv::Mat mask;   // uint8 binary ROI, origin at truncated box coordinates
  };
  using Result = std::vector<Instance>;
  explicit YoloV5Segment(const Config& config);
  ~YoloV5Segment();
  Prepared preprocess(const Yolov5::Input& input) const;
  RawResult infer(const Prepared& prepared);
  Result postprocess(const RawResult& raw) const;
  Result predict(const Yolov5::Input& input);
 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
struct RuntimeOptions;
class SourceImage;
int benchmark_segment(const RuntimeOptions&, const Yolov5::Input&, YoloV5Segment&, size_t);
int report_segment(const RuntimeOptions&, const YoloV5Segment::Result&, SourceImage&);
}
#endif
