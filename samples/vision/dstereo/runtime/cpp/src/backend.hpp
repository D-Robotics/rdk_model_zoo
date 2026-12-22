// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included by exactly one board adapter after its SDK and memory operations.
#include "depth.hpp"
#include "platform_identity.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <opencv2/imgproc.hpp>
#include <set>
namespace ds {
static void require(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
using Shape = std::vector<int>;
struct Layout {
  int role = 0, channels = 1, h = 0, w = 0, bytes = 0;
  long long row = 0, plane = 0;
  bool packed = false;
  std::array<float, 9> scale{}, zero{};
};
static long long checkStrides(hbDNNTensorProperties &p, const Shape &dims,
                              int item, bool input, bool split, long long &row,
                              long long &plane) {
  int rank = int(dims.size());
  long long span = item;
  row = plane = 0;
  (void)input;
  for (int i = rank - 1; i >= 0; --i) {
    require(dims[i] > 0, "Invalid tensor dimension");
    long long step = p.stride[i];
    int aligned = dims[i];
#ifdef DSTEREO_X5
    require(p.alignedShape.numDimensions == rank, "Invalid alignment rank");
    aligned = p.alignedShape.dimensionSize[i];
    require(aligned >= dims[i], "Invalid aligned shape");
    if (!step)
      step = span;
#else
    if (input && step == -1) {
      step = i == rank - 1 || (split && i == 2) ? span : (span + 31) / 32 * 32;
      require(step <= INT_MAX, "Dynamic stride overflow");
      p.stride[i] = step;
    }
#endif
    require(step >= span && step <= INT_MAX && step % item == 0,
            "Invalid tensor stride");
    if (i == rank - 1)
      require(step == item, "Unsupported element stride");
    if (i == (split ? 1 : rank - 2))
      row = step;
    if (i == rank - 3)
      plane = step;
    if (split && i == 2)
      require(step == dims[3], "Invalid interleaved pixel stride");
    span = step * aligned;
  }
  return span;
}
static Layout bind(hbDNNTensor &t, const Spec &spec, bool input, int role,
                   bool split) {
  auto &p = t.properties;
  auto size = input ? spec.input : spec.output;
  int w = size.width, h = size.height;
  bool v2 = spec.variant != "v3.1";
  bool packed = input && !split;
  int c = input ? 1 : (v2 ? 9 : 1);
  if (!input && v2 && role == 0) {
    w /= 4;
    h /= 4;
  }
  Shape expected = {1, c, h, w};
  if (!input && !v2)
    expected = {1, h, w};
  if (split)
    expected = (role % 2) ? Shape{1, h / 2, w / 2, 2} : Shape{1, h, w, 1};
  int rank = p.validShape.numDimensions;
  require(rank >= 2 && rank <= 4, "Invalid rank");
  Shape dims(p.validShape.dimensionSize, p.validShape.dimensionSize + rank);
  int type = p.tensorType;
  bool fp = type == HB_DNN_TENSOR_TYPE_F32;
  bool i16 = type == HB_DNN_TENSOR_TYPE_S16;
  bool u8 = type == HB_DNN_TENSOR_TYPE_U8;
  int item = i16 ? 2 : u8 ? 1 : 4;
  Layout l;
  l.role = role;
  l.channels = c;
  l.w = w;
  l.h = h;
  l.packed = packed;
  l.scale.fill(1);
  if (packed) {
#ifdef DSTEREO_X5
    require(type == HB_DNN_IMG_TYPE_NV12, "Expected packed NV12");
#else
    require(u8, "Expected packed byte input");
#endif
    require(dims == Shape{1, 3, h, w} || dims == Shape{1, h, w, 3} ||
                dims == Shape{1, h * 3 / 2, w, 1} ||
                dims == Shape{1, 1, h * 3 / 2, w} ||
                dims == Shape{h * 3 / 2, w},
            "Wrong packed geometry");
    l.row = w;
    if (dims == Shape{1, h * 3 / 2, w, 1} ||
        dims == Shape{1, 1, h * 3 / 2, w} || rank == 2) {
      auto pitch = p.stride[rank == 2 ? 0 : dims[1] == 1 ? 2 : 1];
      if (pitch > 0) {
        require(pitch >= w && pitch <= INT_MAX / (h * 3 / 2),
                "Invalid NV12 pitch");
        l.row = pitch;
      }
    }
#ifdef DSTEREO_X5
    require(p.alignedShape.numDimensions == rank, "Invalid packed alignment");
    for (int i = 0; i < rank; i++)
      require(p.alignedShape.dimensionSize[i] == dims[i],
              "Unsupported packed padding");
#endif
    long long span = l.row * (h * 3 / 2);
    if (rank == 4 && p.stride[0] > 0) {
      require(p.stride[0] >= span && p.stride[0] <= INT_MAX,
              "Invalid packed batch stride");
      span = p.stride[0];
    }
    auto capacity = static_cast<long long>(p.alignedByteSize);
#ifndef DSTEREO_X5
    if (capacity <= 0)
      capacity = span;
#endif
    require(capacity >= span && capacity <= INT_MAX, "Short NV12 buffer");
    l.bytes = capacity;
    return l;
  }
  require(dims == expected, "Tensor shape mismatch");
  require(input ? u8 : (fp || i16 || type == HB_DNN_TENSOR_TYPE_S32),
          "Invalid tensor dtype");
  if (p.quantiType == SCALE) {
    int n = p.scale.scaleLen, z = p.scale.zeroPointLen;
    require(!fp && p.scale.scaleData &&
                (n == 1 || (n == c && p.quantizeAxis == 1)) &&
                (z == 0 || ((z == 1 || z == n) && p.scale.zeroPointData)),
            "Invalid SCALE metadata");
    for (int i = 0; i < c; i++) {
      l.scale[i] = p.scale.scaleData[n == 1 ? 0 : i];
      require(std::isfinite(l.scale[i]) && l.scale[i] > 0, "Invalid scale");
      if (z)
        l.zero[i] = p.scale.zeroPointData[z == 1 ? 0 : i];
    }
  } else
    require(p.quantiType == NONE && (input || fp), "Missing quantization");
  long long span = checkStrides(p, dims, item, input, split, l.row, l.plane);
  if (split && role % 2)
    l.h /= 2;
  auto capacity = static_cast<long long>(p.alignedByteSize);
  if (input && capacity <= 0)
    capacity = span;
  require(capacity >= span && capacity <= INT_MAX, "Tensor capacity mismatch");
  l.bytes = capacity;
  return l;
}
struct DStereoEstimator::Impl {
  Pack pack{};
  hbDNNHandle_t model{};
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
  void open(const Spec &spec, const char *path) {
    const char **names = nullptr;
    int count = 0;
    require(!hbDNNInitializeFromFiles(&pack, &path, 1) &&
                !hbDNNGetModelNameList(&names, &count, pack) && count == 1 &&
                names && names[0] &&
                !hbDNNGetModelHandle(&model, pack, names[0]),
            "Cannot load unique graph");
    bool v2 = spec.variant != "v3.1";
    for (bool input : {true, false}) {
      require(!(input ? hbDNNGetInputCount(&count, model)
                      : hbDNNGetOutputCount(&count, model)),
              "Tensor count failed");
      bool split = input && count == 4;
      require(input ? count == (spec.target == "x5" ? 2 : 4)
                    : (v2 ? count >= 2 : count == 1),
              "Unexpected tensor count");
      auto &tensors = input ? in : out;
      auto &layouts = input ? inputs : outputs;
      tensors.resize(count);
      std::set<int> seen;
      for (int i = 0; i < count; i++) {
        auto &t = tensors[i];
        const char *name = nullptr;
        require(!(input ? hbDNNGetInputName(&name, model, i)
                        : hbDNNGetOutputName(&name, model, i)) &&
                    name,
                "Missing tensor name");
        require(
            !(input ? hbDNNGetInputTensorProperties(&t.properties, model, i)
                    : hbDNNGetOutputTensorProperties(&t.properties, model, i)),
            "Metadata query failed");
        int role = -1;
        for (int j = 0; j < (input ? count : (v2 ? 2 : 1)); j++) {
          std::string base = std::string(v2 ? "infra" : "img") +
                             std::to_string(1 + (split ? j / 2 : j));
          std::string suffix = split ? (j % 2 ? "uv" : "y") : "";
          std::string expected =
              input ? base + suffix : (v2 ? (j ? "spx" : "disp") : "disp_pred");
          if (name == expected ||
              (split && (name == base + "_" + suffix ||
                         name == base + (j % 2 ? "_UV" : "_Y"))))
            role = j;
        }
        if (!input && v2 && role < 0) {
          // The SDK writes all heads, including unused initialization outputs.
          auto &p = t.properties;
          int rank = p.validShape.numDimensions;
          require(rank >= 2 && rank <= 4, "Invalid rank");
          Shape dims(p.validShape.dimensionSize,
                     p.validShape.dimensionSize + rank);
          int type = p.tensorType;
          bool fp = type == HB_DNN_TENSOR_TYPE_F32;
          bool i16 = type == HB_DNN_TENSOR_TYPE_S16;
          require(fp || i16 || type == HB_DNN_TENSOR_TYPE_S32,
                  "Invalid tensor dtype");
          int item = i16 ? 2 : 4;
          long long row = 0, plane = 0;
          auto span = checkStrides(p, dims, item, false, false, row, plane);
          auto bytes = static_cast<long long>(p.alignedByteSize);
          require(bytes >= span && bytes <= INT_MAX,
                  "Invalid auxiliary capacity");
          layouts.emplace_back();
          layouts.back().role = -1;
          require(!allocate(t, bytes) && memory(t)->virAddr,
                  "Auxiliary allocation failed");
          continue;
        }
        require(role >= 0 && seen.insert(role).second,
                "Unexpected tensor name");
        auto l = bind(t, spec, input, role, split);
        layouts.push_back(l);
        require(!allocate(t, l.bytes) && memory(t)->virAddr,
                "Tensor allocation failed");
      }
      if (!input && v2)
        require(seen.size() == 2, "Missing disp or spx");
    }
  }
};
DStereoEstimator::DStereoEstimator(Spec selection, const std::string &path)
    : impl(std::make_unique<Impl>()), spec(std::move(selection)) {
  require(spec.target == BOARD &&
              rdk::identify_target(rdk::read_native_identity()) == BOARD,
          "Local or build target mismatch");
  require(std::filesystem::path(path).extension() ==
              (spec.target == "x5" ? ".bin" : ".hbm"),
          "Invalid model suffix");
  require(spec.target == "x5"
              ? spec.variant == "v2.7"
              : spec.variant == "v2.4" || spec.variant == "v3.1",
          "Unsupported variant");
  impl->open(spec, path.c_str());
}
DStereoEstimator::~DStereoEstimator() = default;
static cv::Mat nv12(const cv::Mat &image) {
  cv::Mat planar;
  cv::cvtColor(image, planar, cv::COLOR_BGR2YUV_I420);
  int area = image.rows * image.cols;
  std::vector<unsigned char> uv(area / 2);
  for (int i = 0; i < area / 4; i++) {
    uv[2 * i] = planar.data[area + i];
    uv[2 * i + 1] = planar.data[area + area / 4 + i];
  }
  std::memcpy(planar.data + area, uv.data(), uv.size());
  return planar;
}
Heads DStereoEstimator::infer(const Pair &pair) {
  auto &m = *impl;
  for (auto image : {&pair.left, &pair.right})
    require(image->size() == spec.input && image->type() == CV_8UC3,
            "Invalid prepared image");
  cv::Mat views[] = {pair.left, pair.right};
  for (auto &image : views)
    image = nv12(image);
  for (size_t i = 0; i < m.in.size(); i++) {
    auto &t = m.in[i];
    auto &l = m.inputs[i];
    auto *dst = static_cast<unsigned char *>(memory(t)->virAddr);
    std::memset(dst, 0, l.bytes);
    bool split = m.in.size() == 4;
    auto &image = views[split ? l.role / 2 : l.role];
    int start = split && l.role % 2 ? spec.input.height : 0;
    for (int y = 0; y < (l.packed ? image.rows : l.h); y++)
      std::memcpy(dst + y * l.row, image.ptr(start + y), l.w);
    require(!flush(t, true), "Upload failed");
  }
  Task task;
  task.run(m.model, m.in.data(), m.out.data());
  Heads heads(spec.variant == "v3.1" ? 1 : 2);
  for (size_t i = 0; i < m.out.size(); i++) {
    auto &t = m.out[i];
    auto &l = m.outputs[i];
    if (l.role < 0)
      continue;
    require(!flush(t, false), "Download failed");
    auto &a = heads[l.role];
    a.create(l.h * l.channels, l.w, CV_32F);
    for (int c = 0; c < l.channels; c++)
      for (int y = 0; y < l.h; y++) {
        auto *src = static_cast<unsigned char *>(memory(t)->virAddr) +
                    c * l.plane + y * l.row;
        auto *dst = a.ptr<float>(c * l.h + y);
        for (int x = 0; x < l.w; x++) {
          int type = t.properties.tensorType;
          float v = type == HB_DNN_TENSOR_TYPE_F32
                        ? reinterpret_cast<float *>(src)[x]
                    : type == HB_DNN_TENSOR_TYPE_S16
                        ? float(reinterpret_cast<int16_t *>(src)[x])
                        : float(reinterpret_cast<int32_t *>(src)[x]);
          dst[x] = (v - l.zero[c]) * l.scale[c];
        }
      }
  }
  return heads;
}
} // namespace ds
