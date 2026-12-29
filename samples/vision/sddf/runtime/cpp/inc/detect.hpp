/** @file
 * @brief Single-image SDDF detection on RDK X5.
 */
#pragma once
#include <array>
#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

namespace sddf {

/** Pixel geometry of one letterboxed image. */
struct Geometry {
    int width, height;  ///< Original image size.
    int w, h;           ///< Resized content size before padding.
    int left, top;      ///< Content origin on the 640x640 canvas.
};

/** Owned input bytes and the geometry needed to restore source coordinates. */
struct PreparedInput {
    std::vector<unsigned char> nv12;  ///< 640x640 Y followed by 320x320 UV pairs.
    Geometry geometry;                ///< Geometry for this frame.
};

/** Owned float32 heads in stride order 8, 16, 32, with N = 640 / stride. */
struct RawOutputs {
    std::array<std::vector<float>, 3> logits;     ///< Flat (1, 87, N, N) class logits.
    std::array<std::vector<float>, 3> distances;  ///< Flat (1, N, N, 64) DFL logits.
};

/** One class prediction in source-image coordinates. */
struct Detection {
    int class_id;    ///< OVCOD-D class index in [0, 86].
    float score;     ///< Sigmoid score for this class.
    cv::Rect2d box;  ///< Clipped (x, y, width, height) in source pixels.
};
using Results = std::vector<Detection>;  ///< Up to 300 detections, highest score first.

/** Reuses one X5 graph and its buffers. Call serially or use one instance per stream. */
class SDDFDetector {
public:
    /** Load the graph and allocate cached input and output buffers.
     * @param path Path to a single-graph SDDF BIN for X5.
     * @param threshold Exclusive sigmoid score cutoff in (0, 1).
     * @throws std::invalid_argument For an invalid threshold or graph layout.
     * @throws std::runtime_error If the DNN SDK fails to load or allocate.
     */
    explicit SDDFDetector(const std::string &path, float threshold = 0.001f);

    /** Release the SDK buffers and packed model handle. */
    ~SDDFDetector();

    /** Letterbox a nonempty CV_8UC3 BGR image.
     * @return Full-range NV12 (614400 bytes) and the source-to-canvas geometry.
     * @throws std::invalid_argument For an empty image or a different pixel type.
     */
    static PreparedInput preprocess(const cv::Mat &image);

    /** Submit one packed 640x640 NV12 frame and wait for the BPU.
     * @return Six contiguous float32 heads that remain valid across calls.
     * @throws std::invalid_argument For an incorrect NV12 byte count.
     * @throws std::runtime_error If cache synchronization or inference fails.
     */
    RawOutputs infer(const PreparedInput &input);

    /** Decode DFL distances and apply per-class NMS.
     * @param outputs Float32 class and distance heads from infer().
     * @param geometry Pixel sizes and padding from the same frame.
     * @return Score-ordered boxes in source pixels, empty if none survive.
     * @throws std::invalid_argument For invalid sizes or head lengths.
     */
    Results postprocess(const RawOutputs &outputs, const Geometry &geometry) const;

    /** Run all three stages on one CV_8UC3 BGR image.
     * @return Up to 300 scored boxes in original image pixels.
     * @throws std::invalid_argument For invalid image or tensor dimensions.
     * @throws std::runtime_error For a failed SDK operation.
     */
    Results predict(const cv::Mat &image);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    float threshold_;
};
}  // namespace sddf
