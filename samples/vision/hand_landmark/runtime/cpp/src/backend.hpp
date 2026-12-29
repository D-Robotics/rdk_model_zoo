// SPDX-License-Identifier: Apache-2.0
// Included by exactly one SDK adapter, after its memory and task operations.
#include "pipeline.hpp"
#include "platform_identity.h"
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <set>

namespace hand {
static void require(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
using Shape = std::vector<int>;
struct Layout {
  int role, rows, width, step, bytes;
};
static Layout bindTensor(hbDNNTensorProperties &p, int size, bool input,
                         int role) {
  const bool palm = size == 192;
  int rank = p.validShape.numDimensions;
  require(rank >= 2 && rank <= 4, "Bad rank");
  Shape dims(p.validShape.dimensionSize, p.validShape.dimensionSize + rank);
  int rows = size, width = size, item = 1;
  long long capacity = p.alignedByteSize;
  require(p.quantiType == NONE, "Expected unquantized interface");
  if (input) {
#ifdef HAND_X5
    require(p.tensorType == HB_DNN_IMG_TYPE_NV12 &&
                (dims == Shape{1, 3, size, size} ||
                 dims == Shape{1, size, size, 3}),
            "Expected packed NV12");
    require(
        p.alignedShape.numDimensions == rank &&
            std::equal(dims.begin(), dims.end(), p.alignedShape.dimensionSize),
        "Unsupported packed alignment");
    rows = size * 3 / 2;
    require(capacity >= rows * size && capacity <= INT_MAX,
            "Short NV12 buffer");
    return {role, rows, width, size, int(capacity)};
#else
    require(p.tensorType == HB_DNN_TENSOR_TYPE_U8 &&
                dims == (role ? Shape{1, size / 2, size / 2, 2}
                              : Shape{1, size, size, 1}),
            "Invalid split NV12");
    if (role)
      rows /= 2;
#endif
  } else {
    rows = palm ? 2016 : 1;
    width = role ? 1 : (palm ? 18 : 63);
    Shape expected = palm ? Shape{1, rows, width} : Shape{1, width};
    if (rank == 4)
      expected.resize(4, 1);
    require(p.tensorType == HB_DNN_TENSOR_TYPE_F32 && dims == expected,
            "Bad output shape or dtype");
    item = 4;
  }
  // Walk outward from one element, checking that consecutive slices never overlap.
  long long span = item;
  int step = width * item;
  for (int i = rank - 1; i >= 0; --i) {
    long long stride = p.stride[i];
#ifdef HAND_X5
    if (!stride)
      stride = span;
#else
    if (stride == -1 && input) {
      // Nash-P requires 64-byte rows, including the 224-pixel ROI.
      const int alignment = std::string(BOARD) == "s600" ? 64 : 32;
      stride = i >= 2 ? span : (span + alignment - 1) / alignment * alignment;
      p.stride[i] = stride;
    }
#endif
    require(stride >= span && stride <= INT_MAX && stride % item == 0,
            "Invalid tensor stride");
    if (i == 1 && (input || palm))
      step = int(stride);
    else if (i > 0 && dims[i] > 1)
      require(stride == span, "Unsupported pixel padding");
    span = stride * dims[i];
  }
  if (input && capacity <= 0) {
    capacity = span;
    p.alignedByteSize = span;
  }
  require(capacity >= span && capacity <= INT_MAX, "Bad tensor capacity");
  return {role, rows, width, step, int(capacity)};
}

struct Graph::Impl {
  Pack pack{};
  hbDNNHandle_t model{};
  int size;
  std::vector<hbDNNTensor> in, out;
  std::vector<Layout> inputs, outputs;
  ~Impl() {
    for (auto *list : {&in, &out})
      for (auto &t : *list)
        if (memory(t)->virAddr)
          release(t);
    if (pack)
      hbDNNRelease(pack);
  }
  void open(const char *path, int side) {
    size = side;
    const char **names = nullptr;
    int count = 0;
    require(!hbDNNInitializeFromFiles(&pack, &path, 1) &&
                !hbDNNGetModelNameList(&names, &count, pack) && count == 1 &&
                names && names[0] &&
                !hbDNNGetModelHandle(&model, pack, names[0]),
            "Cannot load unique graph");
    using Names = std::vector<std::string>;
    for (bool input : {true, false}) {
      Names expected =
          input ? (std::string(BOARD) == "x5" ? Names{"image"}
                                              : Names{"imagey", "imageuv"})
                : (size == 192 ? Names{"regressors", "classificators"}
                               : Names{"landmarks", "hand_flag", "handedness"});
      require(!(input ? hbDNNGetInputCount(&count, model)
                      : hbDNNGetOutputCount(&count, model)) &&
                  count == int(expected.size()),
              "Tensor count mismatch");
      auto &tensors = input ? in : out;
      auto &layouts = input ? inputs : outputs;
      tensors.resize(count);
      std::set<int> seen;
      for (int i = 0; i < count; ++i) {
        auto &t = tensors[i];
        const char *key = nullptr;
        require(!(input ? hbDNNGetInputName(&key, model, i)
                        : hbDNNGetOutputName(&key, model, i)) &&
                    key,
                "Missing tensor name");
        std::string name = key;
        if (input && count == 2) {
          name = rdk::trim_identity(name);
          name.erase(std::remove(name.begin(), name.end(), '_'), name.end());
        }
        // Bind by name because SDK tensor order can differ from decoder order.
        int role = std::find(expected.begin(), expected.end(), name) -
                   expected.begin();
        require(role < count && seen.insert(role).second,
                "Unexpected tensor name");
        require(
            !(input ? hbDNNGetInputTensorProperties(&t.properties, model, i)
                    : hbDNNGetOutputTensorProperties(&t.properties, model, i)),
            "Metadata query failed");
        auto layout = bindTensor(t.properties, size, input, role);
        layouts.push_back(layout);
        require(!allocate(t, layout.bytes) && memory(t)->virAddr,
                "Tensor allocation failed");
      }
    }
  }
};
Graph::Graph(const std::string &path, int size)
    : impl(std::make_unique<Impl>()) {
  require(rdk::identify_target(rdk::read_native_identity()) == BOARD,
          "Board or build target mismatch");
  require(std::filesystem::path(path).extension() ==
              (std::string(BOARD) == "x5" ? ".bin" : ".hbm"),
          "Model suffix mismatch");
  impl->open(path.c_str(), size);
}
Graph::~Graph() = default;
Raw Graph::infer(const cv::Mat &image) {
  auto &m = *impl;
  require(image.type() == CV_8U && image.rows == m.size * 3 / 2 &&
              image.cols == m.size,
          "Invalid prepared NV12");
  for (size_t i = 0; i < m.in.size(); ++i) {
    auto &t = m.in[i];
    auto l = m.inputs[i];
    auto *dst = static_cast<unsigned char *>(memory(t)->virAddr);
    // Zero row padding before copying Y or UV from the packed NV12 frame.
    std::memset(dst, 0, l.bytes);
    for (int y = 0; y < l.rows; ++y)
      std::memcpy(dst + y * l.step, image.ptr(y + l.role * m.size), l.width);
    // Clean the CPU cache before the BPU reads this plane.
    require(!flush(t, true), "Upload failed");
  }
  Task task;
  task.run(m.model, m.in.data(), m.out.data());
  Raw result(m.out.size());
  for (size_t i = 0; i < m.out.size(); ++i) {
    auto &t = m.out[i];
    auto l = m.outputs[i];
    // Invalidate stale cache lines before reading the completed BPU output.
    require(!flush(t, false), "Download failed");
    // Copy only valid float columns so the decoder never sees aligned padding.
    auto &values = result[l.role];
    values.resize(l.rows * l.width);
    auto *src = static_cast<unsigned char *>(memory(t)->virAddr);
    for (int y = 0; y < l.rows; ++y)
      std::memcpy(values.data() + y * l.width, src + y * l.step,
                  l.width * sizeof(float));
    for (float v : values)
      require(std::isfinite(v), "Nonfinite output");
  }
  return result;
}
} // namespace hand
