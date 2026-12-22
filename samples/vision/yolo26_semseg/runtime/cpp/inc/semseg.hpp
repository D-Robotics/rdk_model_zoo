#pragma once
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>
namespace yolo {
/** Compute first-index maxima after 8x half-pixel interpolation. */
void semantic_argmax(const std::vector<float> &, bool, int,
                     std::vector<uint8_t> &);
struct ImageTransform {
  double scale_x, scale_y;
  int shift_x, shift_y;
};
struct OutputPlan {
  enum Type { F32, I8, U8, I16, I32 } type;
  size_t stride[3];
  std::vector<float> scale, zero;
};
/** One synchronous NV12 stream. Use independent instances for concurrency. */
class Yolo26SemSeg {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  struct Prepared {
    std::vector<uint8_t> y_plane, uv_plane;
    ImageTransform transform;
  };
  struct RawResult {
    std::vector<uint8_t> output_bytes;
    OutputPlan plan;
    bool chw;
    int channels;
    ImageTransform transform;
  };
  /** Open and validate one ADE20K artifact. */
  explicit Yolo26SemSeg(const std::string &path);
  /** Release tensors before unloading the packed model. */
  ~Yolo26SemSeg();
  /** Letterbox BGR pixels and pack NV12 planes. */
  Prepared preprocess(const cv::Mat &) const;
  /** Submit one frame and copy the physical output and decoding plan. */
  RawResult infer(const Prepared &);
  /** Return the zero-based 640-square class map. */
  static cv::Mat postprocess(const RawResult &);
  /** Run all three stages on a single frame. */
  cv::Mat predict(const cv::Mat &image) {
    return postprocess(infer(preprocess(image)));
  }
};
} // namespace yolo
