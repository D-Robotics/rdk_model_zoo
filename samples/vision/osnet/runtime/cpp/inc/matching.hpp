// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace osnet {
constexpr int kWidth = 128;
constexpr int kHeight = 256;
constexpr int kPixels = kWidth * kHeight;
constexpr int kDimensions = 512;

/// One already decoded, tightly packed RGB crop in HWC order.
struct Crop {
    uint32_t width;
    uint32_t height;
    std::vector<uint8_t> rgb;
};

/// Owned input for one crop. Whole-crop descriptors need no geometry context.
struct PreparedInput {
    std::vector<int8_t> planes;    ///< RGB minus 128 in CHW order, also the X5 payload.
    std::vector<float> normalized; ///< S-series only, contiguous F32 NCHW.
};

using Feature = std::array<float, kDimensions>;

/// Load one BIN/HBM per instance. The benchmark pins each worker to core zero.
struct OSNetConfig {
    std::string model_path;
    bool core_zero = false;
};

/// Serial batch-one extractor. Use one instance per concurrent stream.
class OSNet {
  public:
    /// Load the model and allocate cached tensors. Throws runtime_error on SDK or metadata errors.
    explicit OSNet(const OSNetConfig &config);
    /// Free device buffers and the model, leaving previous stage results valid.
    ~OSNet();

    /// Resize to 128x256 with Pillow bilinear rounding. Throws on invalid RGB dimensions or length.
    PreparedInput preprocess(const Crop &crop);
    /// Upload a prepared crop and synchronously copy 512 raw F32 values. Throws on input or SDK
    /// errors.
    Feature infer(const PreparedInput &prepared);
    /// Return an owned L2-normalized F32 vector. Throws on non-finite values.
    Feature postprocess(Feature raw) const;
    /// Compose all three stages for one decoded RGB crop, propagating stage errors.
    Feature predict(const Crop &crop);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace osnet
