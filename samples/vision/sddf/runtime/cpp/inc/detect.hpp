#pragma once
#include <array>
#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>

namespace sddf {
struct Geometry {
    int width, height, w, h, left, top;
};
struct PreparedInput {
    std::vector<unsigned char> nv12;
    Geometry geometry;
};
struct RawOutputs {
    std::array<std::vector<float>, 3> logits, distances;
};
struct Detection {
    int class_id;
    float score;
    cv::Rect2d box;
};
using Results = std::vector<Detection>;

/** One reusable X5 session per independent stream. */
class SDDFDetector {
public:
    /** Load a six-output SDDF graph with a fixed 87-class vocabulary. */
    explicit SDDFDetector(const std::string &path, float threshold = 0.001f);
    ~SDDFDetector();
    /** Letterbox a decoded BGR image and pack full-range NV12. */
    static PreparedInput preprocess(const cv::Mat &image);
    /** Execute a single frame and copy all output tensors into owned memory. */
    RawOutputs infer(const PreparedInput &input);
    /** Decode DFL and return up to 300 source-image boxes after class NMS. */
    Results postprocess(const RawOutputs &outputs, const Geometry &geometry) const;
    /** Run all three stages on a decoded image. */
    Results predict(const cv::Mat &image);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    float threshold_;
};
}  // namespace sddf
