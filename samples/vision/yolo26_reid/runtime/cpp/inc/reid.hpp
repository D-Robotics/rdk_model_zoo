// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace yolo {

/** Physical storage and per-feature quantization for one 512-value output. */
struct OutputPlan {
  enum Type { F32, I8, U8, I16, I32 } type = F32;
  size_t stride = 0;         ///< Byte distance between consecutive features.
  size_t required_bytes = 0; ///< Span through the final feature, including padding.
  std::vector<float> scale, zero; ///< Empty for float32, 512 entries for integers.
};

/** One synchronous NV12 stream. Use independent instances for concurrency. */
class Yolo26ReID {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  /** Compact uint8 NV12 planes: Y (448,448) and interleaved UV (224,224,2). */
  struct Prepared {
    std::vector<uint8_t> y_plane, uv_plane;
  };

  /** Owned SDK bytes and decoding metadata, valid after the model is released. */
  struct RawResult {
    std::vector<uint8_t> output_bytes;
    OutputPlan plan;
  };

  /** Load the BIN or HBM at path and allocate reusable tensors.
   * @throws std::invalid_argument for incompatible tensor descriptors.
   * @throws std::runtime_error if SDK setup or allocation fails.
   */
  explicit Yolo26ReID(const std::string &path);

  /** Release tensors before unloading the packed model. */
  ~Yolo26ReID();

  /** Stretch an HxW CV_8UC3 BGR crop to 448x448 and return NV12 bytes.
   * @throws std::invalid_argument for empty or incorrectly typed images.
   */
  Prepared preprocess(const cv::Mat &) const;

  /** Submit one NV12 frame synchronously and copy its raw 512-value output.
   * @throws std::invalid_argument for mismatched plane sizes.
   * @throws std::runtime_error on upload, execution or cache failure.
   */
  RawResult infer(const Prepared &);

  /** Dequantize and L2-normalize 512 features in double precision.
   * @throws std::invalid_argument for invalid storage, scales or norm.
   */
  static std::vector<double> postprocess(const RawResult &);

  /** Return a unitless 512-element double vector for one CV_8UC3 BGR crop.
   * Propagates input, SDK and decoding exceptions from the three stages.
   */
  std::vector<double> predict(const cv::Mat &image) {
    return postprocess(infer(preprocess(image)));
  }
};

/** Validate the physical span and normalize a 512-element descriptor. */
std::vector<double> normalized_embedding(const Yolo26ReID::RawResult &raw);
} // namespace yolo
