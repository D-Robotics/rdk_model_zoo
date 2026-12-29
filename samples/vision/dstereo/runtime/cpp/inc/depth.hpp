// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <memory>
#include <opencv2/core.hpp>
#include <optional>
#include <string>
#include <vector>

namespace ds {
using Number = std::optional<double>;
/** Geometry in width-height order for one published graph.
 *
 * `target` is x5, s100 or s600; `variant` is v2.4, v2.7 or v3.1; `filename`
 * is the artifact name from variants.json; `input` and `output` are the graph
 * input/output pixel sizes. X5 v2.7 is 640x352, S100/S600 v2.4 is 640x416,
 * and v3.1 is 504x280 (output 576x320) on S100 or 560x308 (output 640x352) on
 * S600.
 */
struct Spec {
  std::string target, variant, filename;
  cv::Size input, output;
};
/** Owned source-resolution results.
 *
 * `disparity` is CV_32F (H x W) in original rectified pixels with invalid or
 * negative pixels set to zero. `depth` is CV_32F metres (H x W) computed as
 * fx * baseline / disparity where disparity > 0 and zero elsewhere; it is
 * empty when calibration was omitted.
 */
struct Result {
  cv::Mat disparity, depth;
};
/** Prepared inputs and original rectified geometry.
 *
 * `left` and `right` are resized CV_8UC3 BGR views at the graph input size;
 * `original` is the source (width, height) of the matching rectified pair.
 */
struct Pair {
  cv::Mat left, right;
  cv::Size original;
};
/** Owned dequantized CV_32F semantic output heads.
 *
 * Layout follows the selected variant: v2.4/v2.7 return two heads, `disp`
 * with (9 * output_h / 4) rows x (output_w / 4) columns and `spx` with
 * (9 * output_h) rows x output_w columns (channels stacked along rows); v3.1
 * returns one `disp_pred` head with output_h rows x output_w columns. Values
 * are dequantized `(raw - zero) * scale` in model output pixels.
 */
using Heads = std::vector<cv::Mat>;
/** Validate the optional calibration pair.
 *
 * Both values must be supplied together as finite positive numbers.
 *
 * @throws std::invalid_argument If only one value is supplied, or either
 *   value is non-finite or non-positive.
 */
void validate(Number fx, Number baseline);
/** Own one validated graph and its reusable input/output buffers.
 *
 * The constructor checks the compiled BOARD identity against the local board,
 * the artifact suffix and supported target/variant pair, loads the graph,
 * validates all tensor metadata and allocates reusable tensors. It never sets
 * or mutates HB_DNN_USER_DEFINED_L2M_SIZES. The destructor releases every
 * allocated input/output tensor and the packed model handle. The class is
 * non-copyable. No internal synchronization is provided: calls on one
 * estimator must be serialized by the caller; use separate instances for
 * concurrent workers. The static postprocess stage is stateless.
 */
class DStereoEstimator {
  struct Impl;
  std::unique_ptr<Impl> impl;
  Spec spec;

public:
  /** Load a compiled model matching the selected geometry and local board.
   *
   * @param selection Target/variant/geometry row from variants.json.
   * @param path Compiled artifact path; `.bin` for X5, `.hbm` for S100/S600.
   * @throws std::runtime_error If the local/build target, model suffix or
   *   target/variant pair is invalid, or graph loading, tensor metadata
   *   validation or buffer allocation fails.
   */
  DStereoEstimator(Spec selection, const std::string &path);
  /** Release all allocated input/output tensors and the packed model. */
  ~DStereoEstimator();
  /** Resize matching rectified uint8 BGR views for the graph.
   *
   * @param left Rectified CV_8UC3 BGR left frame.
   * @param right Matching CV_8UC3 BGR right frame.
   * @return Resized CV_8UC3 views at Spec::input and the original size.
   * @throws std::invalid_argument If either frame is empty, sizes or types
   *   differ, or a frame is not CV_8UC3.
   */
  Pair preprocess(const cv::Mat &left, const cv::Mat &right) const;
  /** Encode both views, run the graph and return owned float heads.
   *
   * X5 v2.7 graphs take two packed NV12 inputs (`infra1`, `infra2`);
   * S100/S600 v2.4 graphs take four split Y/UV inputs (`infra1_y`,
   * `infra1_uv`, `infra2_y`, `infra2_uv`); v3.1 graphs take `img1_y`,
   * `img1_uv`, `img2_y`, `img2_uv`. SCALE-quantized integer outputs are
   * dequantized with `(raw - zero) * scale` into owned CV_32F heads; F32
   * outputs are copied directly. Auxiliary S100 v2.4 outputs (`initdisp`,
   * `initspx`) are allocated for the SDK and ignored in the returned heads.
   *
   * @param pair Prepared views from preprocess().
   * @return Owned dequantized CV_32F semantic heads in the layout documented
   *   by Heads.
   * @throws std::runtime_error If a prepared image is invalid or tensor
   *   upload, inference or download fails.
   */
  Heads infer(const Pair &pair);
  /** Fuse heads and restore source-pixel disparity with optional depth.
   *
   * Static and SDK-free. For v2.4/v2.7 the nine coarse disparity candidates
   * in heads[0] are fused with full-resolution weights in heads[1] by
   * nine-channel weighted convex upsampling; for v3.1 heads[0] is the single
   * disparity plane. Negative disparity is clamped to zero; when the plane
   * differs from `original`, it is resized with INTER_LINEAR and scaled by
   * original.width / plane.cols. Depth is fx * baseline / disparity where
   * disparity > 0 and zero elsewhere.
   *
   * @param heads One or two finite CV_32F heads from infer().
   * @param original Original rectified (width, height).
   * @param fx Optional finite positive focal length in source pixels.
   * @param baseline Optional finite positive baseline in metres.
   * @return Source-resolution CV_32F disparity and optional depth in metres.
   * @throws std::invalid_argument If calibration, geometry, head types,
   *   pyramid dimensions or fused values are invalid.
   * @throws std::overflow_error If restored disparity or depth is non-finite.
   */
  static Result postprocess(const Heads &heads, cv::Size original,
                            Number fx = {}, Number baseline = {});
  /** Run preprocess, infer and postprocess for one rectified stereo pair.
   *
   * @param left Rectified CV_8UC3 BGR left frame.
   * @param right Matching rectified CV_8UC3 BGR right frame.
   * @param fx Optional finite positive focal length in source pixels; must be
   *   supplied together with baseline.
   * @param baseline Optional finite positive baseline in metres; must be
   *   supplied together with fx.
   * @return Source-resolution CV_32F disparity and optional depth in metres.
   * @throws std::invalid_argument If calibration or input frames are invalid.
   * @throws std::runtime_error If graph execution fails.
   * @throws std::overflow_error If restored disparity or depth is non-finite.
   */
  Result predict(const cv::Mat &left, const cv::Mat &right, Number fx = {},
                 Number baseline = {});
};
} // namespace ds
