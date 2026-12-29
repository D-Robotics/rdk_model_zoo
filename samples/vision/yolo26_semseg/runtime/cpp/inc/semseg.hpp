// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace yolo {

/** Compute first-index maxima after 8x half-pixel interpolation. */
void semantic_argmax(const std::vector<float> &, bool, int,
                     std::vector<uint8_t> &);

/** Source-to-canvas scale factors and left/top offsets in canvas pixels. */
struct ImageTransform {
  double scale_x, scale_y;
  int shift_x, shift_y;
};

/** Three byte strides in CHW or HWC order and per-class SCALE parameters. */
struct OutputPlan {
  enum Type { F32, I8, U8, I16, I32 } type;
  size_t stride[3];
  std::vector<float> scale, zero;
};

/** Own a reusable SDK session and tensors. Use one instance per stream. */
class Yolo26SemSeg {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  /** Compact uint8 Y (640x640), UV (320x320x2) and frame geometry. */
  struct Prepared {
    std::vector<uint8_t> y_plane, uv_plane;
    ImageTransform transform;
  };

  /** Owned batch-one logits including SDK padding. chw selects CHW over HWC. */
  struct RawResult {
    std::vector<uint8_t> output_bytes;
    OutputPlan plan;
    bool chw;
    int channels;
    // For mapping padded canvas IDs back to the original frame.
    ImageTransform transform;
  };

  /** Load a local X5 .bin or S-series .hbm from path.
   * @throws std::invalid_argument for incompatible tensor metadata.
   * @throws std::runtime_error on model loading or SDK allocation failure.
   */
  explicit Yolo26SemSeg(const std::string &path);
  /** Release tensors before unloading the packed model. */
  ~Yolo26SemSeg();

  /** Letterbox a CV_8UC3 BGR frame to 640x640 and return owned NV12 planes.
   * @throws std::invalid_argument for empty or incorrectly typed images.
   */
  Prepared preprocess(const cv::Mat &) const;

  /** Submit one frame and copy 150x80x80 CHW or 80x80x150 HWC logits.
   * @throws std::invalid_argument for incorrect NV12 plane sizes.
   * @throws std::runtime_error on upload, execution or cache failure.
   */
  RawResult infer(const Prepared &);

  /** Decode float or quantized logits into an owned 640x640 CV_8U map.
   * @throws std::invalid_argument for malformed or nonfinite scores.
   */
  static cv::Mat postprocess(const RawResult &);

  /** Map a CV_8UC3 BGR frame to 640x640 CV_8U IDs 0-149 including padding.
   * Propagates input, SDK and decoding errors from the three stages.
   */
  cv::Mat predict(const cv::Mat &image) {
    return postprocess(infer(preprocess(image)));
  }
};
} // namespace yolo
