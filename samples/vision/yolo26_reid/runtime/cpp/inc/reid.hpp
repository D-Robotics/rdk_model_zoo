#pragma once
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>
namespace yolo {
struct OutputPlan {
  enum Type { F32, I8, U8, I16, I32 } type = F32;
  size_t stride = 0, required_bytes = 0;
  std::vector<float> scale, zero;
};
/** One synchronous NV12 stream. Use independent instances for concurrency. */
class Yolo26ReID {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  struct Prepared {
    std::vector<uint8_t> y_plane, uv_plane;
  };
  struct RawResult {
    std::vector<uint8_t> output_bytes;
    OutputPlan plan;
  };
  /** Open and validate one ReID artifact. */
  explicit Yolo26ReID(const std::string &path);
  /** Release tensors before unloading the packed model. */
  ~Yolo26ReID();
  /** Stretch BGR pixels and pack NV12 planes. */
  Prepared preprocess(const cv::Mat &) const;
  /** Submit one frame and copy the physical output and decoding plan. */
  RawResult infer(const Prepared &);
  /** Return an owned unit descriptor. */
  static std::vector<double> postprocess(const RawResult &);
  /** Run all three stages on a single frame. */
  std::vector<double> predict(const cv::Mat &image) {
    return postprocess(infer(preprocess(image)));
  }
};
/** Validate the physical span and normalize a 512-element descriptor. */
std::vector<double> normalized_embedding(const Yolo26ReID::RawResult &raw);
} // namespace yolo
