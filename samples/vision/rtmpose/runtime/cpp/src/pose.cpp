// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#ifdef RTMPOSE_X5
#include <dnn/hb_dnn.h>
#include <dnn/hb_sys.h>
#include <stdexcept>
namespace pose {
using Pack = hbPackedDNNHandle_t;
static auto memory(hbDNNTensor &t) { return &t.sysMem[0]; }
static int allocate(hbDNNTensor &t, int bytes) {
  return hbSysAllocCachedMem(memory(t), bytes);
}
static void release(hbDNNTensor &t) { hbSysFreeMem(memory(t)); }
static int flush(hbDNNTensor &t, bool input) {
  return hbSysFlushMem(memory(t), input ? HB_SYS_MEM_CACHE_CLEAN
                                        : HB_SYS_MEM_CACHE_INVALIDATE);
}
struct Task {
  hbDNNTaskHandle_t task{};
  Task() = default;
  Task(const Task &) = delete;
  Task &operator=(const Task &) = delete;
  ~Task() {
    if (task)
      hbDNNReleaseTask(task);
  }
  void run(hbDNNHandle_t model, hbDNNTensor *in, hbDNNTensor *out) {
    // X5 submits work during inference. Wait before reading the output buffers.
    hbDNNInferCtrlParam ctrl;
    HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
    if (hbDNNInfer(&task, &out, in, model, &ctrl) || hbDNNWaitTaskDone(task, 0))
      throw std::runtime_error("HB-DNN inference failed");
    auto completed = task;
    task = nullptr;
    if (hbDNNReleaseTask(completed))
      throw std::runtime_error("hbDNNReleaseTask failed");
  }
};
} // namespace pose
#else
#include <hobot/dnn/hb_dnn.h>
#include <hobot/hb_ucp.h>
#include <stdexcept>
namespace pose {
using Pack = hbDNNPackedHandle_t;
static auto memory(hbDNNTensor &t) { return &t.sysMem; }
static int allocate(hbDNNTensor &t, int bytes) {
  return hbUCPMallocCached(memory(t), bytes, 0);
}
static void release(hbDNNTensor &t) { hbUCPFree(memory(t)); }
static int flush(hbDNNTensor &t, bool input) {
  return hbUCPMemFlush(memory(t), input ? HB_SYS_MEM_CACHE_CLEAN
                                        : HB_SYS_MEM_CACHE_INVALIDATE);
}
struct Task {
  hbUCPTaskHandle_t task{};
  Task() = default;
  Task(const Task &) = delete;
  Task &operator=(const Task &) = delete;
  ~Task() {
    if (task)
      hbUCPReleaseTask(task);
  }
  void run(hbDNNHandle_t model, hbDNNTensor *in, hbDNNTensor *out) {
    // UCP creates a task first, then schedules it on an available BPU core.
    hbUCPSchedParam schedule;
    HB_UCP_INITIALIZE_SCHED_PARAM(&schedule);
    schedule.backend = HB_UCP_BPU_CORE_ANY;
    if (hbDNNInferV2(&task, out, in, model) ||
        hbUCPSubmitTask(task, &schedule) || hbUCPWaitTaskDone(task, 0))
      throw std::runtime_error("UCP inference failed");
    auto completed = task;
    task = nullptr;
    if (hbUCPReleaseTask(completed))
      throw std::runtime_error("hbUCPReleaseTask failed");
  }
};
} // namespace pose
#endif
#include "platform_identity.h"
#include "pose.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <opencv2/imgproc.hpp>
#include <set>
namespace pose {
static void require(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
using Shape = std::vector<int>;
struct Layout {
  int role = 0, channels = 1, h = 0, w = 0, bytes = 0;
  long long row = 0, plane = 0;
  bool packed = false;
  std::array<float, 133> scale{}, zero{};
};
static long long checkStrides(hbDNNTensorProperties &p, const Shape &dims,
                              int item, bool input, bool split, long long &row,
                              long long &plane) {
  int rank = int(dims.size());
  long long span = item;
  row = plane = 0;

  // Walk outward from a single element so no stride overlaps an inner dimension.
  for (int i = rank - 1; i >= 0; --i) {
    require(dims[i] > 0, "Invalid tensor dimension");
    long long step = p.stride[i];
    int aligned = dims[i];
#ifdef RTMPOSE_X5
    require(p.alignedShape.numDimensions == rank, "Invalid alignment rank");
    aligned = p.alignedShape.dimensionSize[i];
    require(aligned >= dims[i], "Invalid aligned shape");
    if (!step)
      step = span;
#else
    // Resolve dynamic UCP pitches on 32-byte boundaries, keeping UV pairs adjacent.
    if (input && step == -1) {
      step = i == rank - 1 || (split && i == 2) ? span : (span + 31) / 32 * 32;
      require(step <= INT_MAX, "Dynamic stride overflow");
      p.stride[i] = step;
    }
#endif
    require(step >= span && step <= INT_MAX && step % item == 0,
            "Invalid tensor stride");
    if (i == rank - 1 || (!input && i == 2))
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
  int w = spec.input.width, h = spec.input.height;
  bool packed = input && !split;
  int c = input ? 1 : spec.points;
  if (!input) {
    // One row per keypoint, with two SimCC bins per pixel on the selected axis.
    w = 2 * (role ? h : w);
    h = 1;
  }
  Shape expected = {1, c, w};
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
#ifdef RTMPOSE_X5
    require(type == HB_DNN_IMG_TYPE_NV12 && p.quantiType == NONE,
            "Expected packed NV12");
#else
    require(u8, "Expected packed byte input");
#endif
    require(dims == Shape{1, 3, h, w} || dims == Shape{1, h, w, 3} ||
                dims == Shape{1, h * 3 / 2, w, 1} ||
                dims == Shape{1, 1, h * 3 / 2, w} ||
                dims == Shape{h * 3 / 2, w},
            "Wrong packed geometry");
    // Logical three-channel shapes still carry only H luma rows and H/2 UV rows.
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
#ifdef RTMPOSE_X5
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
#ifndef RTMPOSE_X5
    if (capacity <= 0)
      capacity = span;
#endif
    require(capacity >= span && capacity <= INT_MAX, "Short NV12 buffer");
    l.bytes = capacity;
    return l;
  }
  if (!input && spec.target == "x5" && rank == 4)
    expected.push_back(1);
  require(dims == expected, "Tensor shape mismatch");
  require(input ? u8 : (fp || i16 || type == HB_DNN_TENSOR_TYPE_S32),
          "Invalid tensor dtype");
  // Expand shared scales and zero points so decoding can index them by keypoint.
  if (p.quantiType == SCALE) {
    int n = p.scale.scaleLen, z = p.scale.zeroPointLen;
    require(!input && !fp && p.scale.scaleData &&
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
  if (!input)
    l.plane = p.stride[1] > 0 ? p.stride[1] : (rank == 3 ? l.row : l.plane);
  if (split && role == 1)
    l.h /= 2;
  auto capacity = static_cast<long long>(p.alignedByteSize);
  // UCP pyramid planes may advertise -1 for both pitch and capacity.
  if (input && capacity == -1) {
    require(span <= INT_MAX, "Dynamic plane too large");
    p.alignedByteSize = span;
    capacity = span;
  }
  require(capacity >= span && capacity <= INT_MAX, "Tensor capacity mismatch");
  l.bytes = capacity;
  return l;
}
struct RTMPose::Impl {
  Pack pack{};
  hbDNNHandle_t model{};
  std::vector<hbDNNTensor> in, out;
  std::vector<Layout> inputs, outputs;
  ~Impl() {
    // Construction can fail partway through allocation. Free only acquired buffers.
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
    for (bool input : {true, false}) {
      require(!(input ? hbDNNGetInputCount(&count, model)
                      : hbDNNGetOutputCount(&count, model)),
              "Tensor count failed");
      bool split = input && spec.target != "x5";
      require(count == (input && !split ? 1 : 2), "Unexpected tensor count");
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
        // Keep SDK order for execution, but use names to identify Y/UV and x/y.
        int role = -1;
        std::string key(name);
        if (!input)
          role = key == "simcc_x" ? 0 : key == "simcc_y" ? 1 : -1;
        else if (!split)
          role = key == "image" ? 0 : -1;
        else if (key == "image_y" || key == "imagey" || key == "image_Y")
          role = 0;
        else if (key == "image_uv" || key == "imageuv" || key == "image_UV")
          role = 1;
        require(role >= 0 && seen.insert(role).second,
                "Unexpected tensor name");
        auto l = bind(t, spec, input, role, split);
        layouts.push_back(l);
        require(!allocate(t, l.bytes) && memory(t)->virAddr,
                "Tensor allocation failed");
      }
    }
  }
};
Spec profile(const std::string &target, const std::string &variant) {
  if (variant == "body-17")
    return {target, variant, {192, 256}, 17};
  if (variant == "hand-21")
    return {target, variant, {256, 256}, 21};
  if (variant == "wholebody-133")
    return {target, variant, {192, 256}, 133};
  throw std::invalid_argument("Unknown variant");
}
RTMPose::RTMPose(const std::string &path, const std::string &target,
                 const std::string &variant)
    : impl(std::make_unique<Impl>()), spec(profile(target, variant)) {
  require(spec.target == BOARD &&
              rdk::identify_target(rdk::read_native_identity()) == BOARD,
          "Local or build target mismatch");
  require(std::filesystem::path(path).extension() ==
              (spec.target == "x5" ? ".bin" : ".hbm"),
          "Invalid model suffix");
  impl->open(spec, path.c_str());
}
RTMPose::~RTMPose() = default;
static cv::Mat nv12(const cv::Mat &image) {
  cv::Mat planar;
  cv::cvtColor(image, planar, cv::COLOR_BGR2YUV_I420);
  // I420 stores Y, U and V separately. Keep Y and interleave U/V for NV12.
  int area = image.rows * image.cols;
  std::vector<unsigned char> uv(area / 2);
  for (int i = 0; i < area / 4; i++) {
    uv[2 * i] = planar.data[area + i];
    uv[2 * i + 1] = planar.data[area + area / 4 + i];
  }
  std::memcpy(planar.data + area, uv.data(), uv.size());
  return planar;
}
Prepared RTMPose::preprocess(const cv::Mat &image,
                             std::optional<Box> box) const {
  require(!image.empty() && image.type() == CV_8UC3, "Expected BGR uint8");
  auto [a, b, c, d] =
      box.value_or(Box{0, 0, double(image.cols), double(image.rows)});
  for (double v : {a, b, c, d})
    require(std::isfinite(v) && std::abs(v) <= 1e8, "Invalid bbox");
  require(c > a && d > b, "Empty bbox");
  int w = spec.input.width, h = spec.input.height;
  // Match the model aspect ratio without stretching the subject, then pad by 25%.
  double scale = 1.25 * std::max((c - a) / w, (d - b) / h);
  double x = (a + c - w * scale) * .5, y = (b + d - h * scale) * .5;
  cv::Mat crop;
  // Map destination pixels back into the source. Out-of-frame samples are black.
  cv::warpAffine(image, crop, cv::Matx23d(scale, 0, x, 0, scale, y), spec.input,
                 cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
  auto packed = nv12(crop);
  // X5 reads one NV12 buffer. UCP expects independent Y and UV planes.
  if (spec.target == "x5")
    return {{packed}, {scale, x, y}};
  return {
      {packed.rowRange(0, h).clone(), packed.rowRange(h, h + h / 2).clone()},
      {scale, x, y}};
}
Heads RTMPose::infer(const Prepared &prepared) {
  auto &m = *impl;
  require(prepared.planes.size() == m.in.size(), "Wrong plane count");
  for (size_t i = 0; i < m.in.size(); i++) {
    auto &t = m.in[i];
    auto &l = m.inputs[i];
    auto *dst = static_cast<unsigned char *>(memory(t)->virAddr);
    // Clear padding between rows before copying pixels at the SDK pitch.
    std::memset(dst, 0, l.bytes);
    auto &image = prepared.planes[l.role];
    require(image.type() == CV_8UC1 && image.cols == l.w &&
                image.rows == (l.packed ? l.h * 3 / 2 : l.h),
            "Invalid plane");
    for (int y = 0; y < image.rows; y++)
      std::memcpy(dst + y * l.row, image.ptr(y), l.w);
    // Clean the CPU cache so the BPU sees the newly written input.
    require(!flush(t, true), "Upload failed");
  }
  Task task;
  task.run(m.model, m.in.data(), m.out.data());
  Heads heads;
  for (size_t i = 0; i < m.out.size(); i++) {
    auto &t = m.out[i];
    auto &l = m.outputs[i];
    // Invalidate cached output before reading the values written by the BPU.
    require(!flush(t, false), "Download failed");
    auto &a = heads[l.role];
    a.create(l.channels, l.w, CV_32F);
    for (int c = 0; c < l.channels; c++) {
      // Skip alignment bytes between keypoints and copy only the valid bins.
      auto *src =
          static_cast<unsigned char *>(memory(t)->virAddr) + c * l.plane;
      auto *dst = a.ptr<float>(c);
      for (int x = 0; x < l.w; x++) {
        int type = t.properties.tensorType;
        float v = type == HB_DNN_TENSOR_TYPE_F32
                      ? reinterpret_cast<float *>(src)[x]
                  : type == HB_DNN_TENSOR_TYPE_S16
                      ? float(reinterpret_cast<int16_t *>(src)[x])
                      : float(reinterpret_cast<int32_t *>(src)[x]);
        // Float heads use zero point 0 and scale 1. Integer heads use SCALE metadata.
        dst[x] = (v - l.zero[c]) * l.scale[c];
      }
    }
  }
  return heads;
}

Result RTMPose::postprocess(const Heads &raw, const Context &ctx) const {
  require(std::isfinite(ctx.scale) && ctx.scale > 0 &&
              std::isfinite(ctx.left) && std::isfinite(ctx.top),
          "Invalid affine context");
  Result result(spec.points);
  for (int axis = 0; axis < 2; ++axis) {
    const auto &head = raw[axis];
    require(head.type() == CV_32FC1 && head.rows == spec.points &&
                head.cols == 2 * (axis ? spec.input.height : spec.input.width),
            "Invalid logits");
    for (int k = 0; k < spec.points; ++k) {
      auto row = head.ptr<float>(k);
      // Search each 1D row independently. Strict comparison keeps the first maximum.
      int peak = 0;
      for (int i = 0; i < head.cols; ++i) {
        require(std::isfinite(row[i]), "Nonfinite logit");
        if (row[i] > row[peak])
          peak = i;
      }
      // Convert half-pixel bins to crop pixels, then recover the source coordinate.
      result[k][axis] =
          float(peak * .5 * ctx.scale + (axis ? ctx.top : ctx.left));
      // Keep the weaker of the two peak logits as the signed keypoint score.
      result[k][2] = axis ? std::min(result[k][2], row[peak]) : row[peak];
    }
  }
  return result;
}
Result RTMPose::predict(const cv::Mat &image, std::optional<Box> box) {
  auto prepared = preprocess(image, box);
  auto outputs = infer(prepared);
  return postprocess(outputs, prepared.context);
}
} // namespace pose
