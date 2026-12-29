// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#ifdef XFEAT_X5
#include <dnn/hb_dnn.h>
#include <dnn/hb_sys.h>
#include <stdexcept>

namespace xfeat {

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
    hbDNNInferCtrlParam ctrl;
    HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
    // X5 submits immediately. Wait before the caller reads any output tensor.
    if (hbDNNInfer(&task, &out, in, model, &ctrl) || hbDNNWaitTaskDone(task, 0))
      throw std::runtime_error("HB-DNN inference failed");
    // Disarm the destructor before release so an error cannot trigger a second release.
    auto completed = task;
    task = nullptr;
    if (hbDNNReleaseTask(completed))
      throw std::runtime_error("hbDNNReleaseTask failed");
  }
};
} // namespace xfeat
#else
#include <hobot/dnn/hb_dnn.h>
#include <hobot/hb_ucp.h>
#include <stdexcept>

namespace xfeat {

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
    hbUCPSchedParam schedule;
    HB_UCP_INITIALIZE_SCHED_PARAM(&schedule);
    // UCP separates task creation from submission and can schedule on any BPU core.
    schedule.backend = HB_UCP_BPU_CORE_ANY;
    if (hbDNNInferV2(&task, out, in, model) ||
        hbUCPSubmitTask(task, &schedule) || hbUCPWaitTaskDone(task, 0))
      throw std::runtime_error("UCP inference failed");
    // Disarm the destructor before release so an error cannot trigger a second release.
    auto completed = task;
    task = nullptr;
    if (hbUCPReleaseTask(completed))
      throw std::runtime_error("hbUCPReleaseTask failed");
  }
};
} // namespace xfeat
#endif
#include "matching.hpp"
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include "platform_identity.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <set>

namespace xfeat {

static void require(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

using Shape = std::vector<int>;
struct Layout {
  int role = 0, channels = 1, h = 0, w = 0, bytes = 0;
  long long row = 0, plane = 0;
  bool packed = false;
  std::array<float, 65> scale{}, zero{};
};

static long long checkStrides(hbDNNTensorProperties &p, const Shape &dims,
                              int item, bool split, long long &row,
                              long long &plane) {
  int rank = int(dims.size());
  long long span = item;
  row = plane = 0;

  // Walk outward from one element so each stride covers the entire inner span.
  for (int i = rank - 1; i >= 0; --i) {
    require(dims[i] > 0, "Invalid tensor dimension");
    long long step = p.stride[i];
    int aligned = dims[i];
#ifdef XFEAT_X5
    require(p.alignedShape.numDimensions == rank, "Invalid alignment rank");
    aligned = p.alignedShape.dimensionSize[i];
    require(aligned >= dims[i], "Invalid aligned shape");
    if (!step)
      step = span;
#else
    // Keep U and V interleaved and round dynamic row and batch strides to 32 bytes.
    if (split && step == -1) {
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

static Layout bind(hbDNNTensor &t, bool input, int role, bool split) {
  auto &p = t.properties;
  int w = input ? 640 : 80, h = input ? 480 : 60;
  bool packed = input && !split;
  int c = input ? 1 : role == 0 ? 64 : role == 1 ? 65 : 1;
  Shape expected = {1, c, h, w};
  if (split)
    expected = (role % 2) ? Shape{1, h / 2, w / 2, 2} : Shape{1, h, w, 1};
  int rank = p.validShape.numDimensions;
  require(rank >= 2 && rank <= 4, "Invalid rank");
  Shape dims(p.validShape.dimensionSize, p.validShape.dimensionSize + rank);
  int type = p.tensorType;
  bool fp = type == HB_DNN_TENSOR_TYPE_F32;
  bool i8 = type == HB_DNN_TENSOR_TYPE_S8;
  bool i16 = type == HB_DNN_TENSOR_TYPE_S16;
  bool u8 = type == HB_DNN_TENSOR_TYPE_U8;
  int item = i16 ? 2 : (u8 || i8) ? 1 : 4;
  Layout l;
  l.role = role;
  l.channels = c;
  l.w = w;
  l.h = h;
  l.packed = packed;
  l.scale.fill(1);
  if (packed) {
#ifdef XFEAT_X5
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
    // Packed NV12 holds 480 luma rows followed by 240 chroma rows.
    // Only byte-shaped metadata describes the physical pitch directly.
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
#ifdef XFEAT_X5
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
#ifndef XFEAT_X5
    if (capacity <= 0)
      capacity = span;
#endif
    require(capacity >= span && capacity <= INT_MAX, "Short NV12 buffer");
    l.bytes = capacity;
    return l;
  }
  require(dims == expected, "Tensor shape mismatch");
  require(input ? u8 : (fp || i8 || i16 || type == HB_DNN_TENSOR_TYPE_S32),
          "Invalid tensor dtype");
  // Expand per-tensor or per-channel values once for the output conversion loop.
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
  long long span = checkStrides(p, dims, item, split, l.row, l.plane);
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

struct XFeat::Impl {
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
  void open(const char *path) {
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
      bool split = input && std::string(BOARD) != "x5";
      require(count == (input ? (split ? 2 : 1) : 3),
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
        // Bind by name so a different SDK tensor order preserves Y/UV and head roles.
        int role = -1;
        std::string key(name);
        if (!input)
          role = key == "feats"         ? 0
                 : key == "keypoints"   ? 1
                 : key == "reliability" ? 2
                                        : -1;
        else if (!split)
          role = key == "image" ? 0 : -1;
        else if (key == "image_y" || key == "imagey" || key == "image_Y")
          role = 0;
        else if (key == "image_uv" || key == "imageuv" || key == "image_UV")
          role = 1;
        require(role >= 0 && seen.insert(role).second,
                "Unexpected tensor name");
        auto l = bind(t, input, role, split);
        layouts.push_back(l);
        require(!allocate(t, l.bytes) && memory(t)->virAddr,
                "Tensor allocation failed");
      }
    }
  }
};

XFeat::XFeat(const std::string &path, const std::string &target, int maxKpts)
    : impl(std::make_unique<Impl>()), limit(maxKpts) {
  require(limit > 0 && limit <= 307200, "Invalid max-kpts");
  require(target == BOARD &&
              rdk::identify_target(rdk::read_native_identity()) == BOARD,
          "Local or build target mismatch");
  require(std::filesystem::path(path).extension() ==
              (target == "x5" ? ".bin" : ".hbm"),
          "Invalid model suffix");
  impl->open(path.c_str());
}

XFeat::~XFeat() = default;
static cv::Mat nv12(const cv::Mat &image) {
  cv::Mat planar;
  cv::cvtColor(image, planar, cv::COLOR_BGR2YUV_I420);
  // I420 stores U and V separately. Interleave them after Y for NV12.
  int area = image.rows * image.cols;
  std::vector<unsigned char> uv(area / 2);
  for (int i = 0; i < area / 4; i++) {
    uv[2 * i] = planar.data[area + i];
    uv[2 * i + 1] = planar.data[area + area / 4 + i];
  }
  std::memcpy(planar.data + area, uv.data(), uv.size());
  return planar;
}

Prepared XFeat::preprocess(const cv::Mat &image) const {
  require(!image.empty() && image.type() == CV_8UC3, "Expected uint8 BGR");
  cv::Mat resized, gray(480, 640, CV_64F);
  // Resize directly to the full frame. The inverse map needs two scales and no padding.
  cv::resize(image, resized, {640, 480}, 0, 0, cv::INTER_LINEAR_EXACT);
  for (int i = 0; i < 640 * 480; ++i) {
    auto v = resized.at<cv::Vec3b>(i);
    gray.at<double>(i) = (v[0] + v[1] + v[2]) / 3.;
  }
  // Standardize the channel mean per image and encode 32 levels per standard deviation.
  cv::Scalar mean, sd;
  cv::meanStdDev(gray, mean, sd);
  double scale = 32 / std::sqrt(sd[0] * sd[0] + 1e-5);
  for (int i = 0; i < 640 * 480; ++i) {
    auto v = std::floor((gray.at<double>(i) - mean[0]) * scale + 128.5);
    resized.at<cv::Vec3b>(i) = cv::Vec3b::all(cv::saturate_cast<uchar>(v));
  }
  auto packed = nv12(resized);
  if (std::string(BOARD) == "x5")
    return {{packed}, image.size()};
  // Split UCP inputs at the first chroma row and give each plane independent storage.
  return {{packed.rowRange(0, 480).clone(), packed.rowRange(480, 720).clone()},
          image.size()};
}

Heads XFeat::infer(const Prepared &prepared) {
  auto &m = *impl;
  require(prepared.planes.size() == m.in.size(), "Wrong plane count");
  for (size_t i = 0; i < m.in.size(); i++) {
    auto &t = m.in[i];
    auto &l = m.inputs[i];
    auto *dst = static_cast<unsigned char *>(memory(t)->virAddr);
    // Zero SDK alignment padding before copying each valid row at its physical pitch.
    std::memset(dst, 0, l.bytes);
    auto &image = prepared.planes[l.role];
    require(image.type() == CV_8UC1 && image.cols == l.w &&
                image.rows == (l.packed ? l.h * 3 / 2 : l.h),
            "Invalid plane");
    for (int y = 0; y < image.rows; y++)
      std::memcpy(dst + y * l.row, image.ptr(y), l.w);
    // Clean the CPU cache so the BPU sees every uploaded row.
    require(!flush(t, true), "Upload failed");
  }
  Task task;
  task.run(m.model, m.in.data(), m.out.data());
  Heads heads;
  for (size_t i = 0; i < m.out.size(); i++) {
    auto &t = m.out[i];
    auto &l = m.outputs[i];
    // Invalidate stale cache lines before reading the completed BPU outputs.
    require(!flush(t, false), "Download failed");
    auto &a = heads[l.role];
    // Flatten channel and row into an owned matrix, skipping SDK padding.
    a.create(l.channels * l.h, l.w, CV_32F);
    for (int c = 0; c < l.channels; c++)
      for (int y = 0; y < l.h; ++y) {
        auto *src = static_cast<unsigned char *>(memory(t)->virAddr) +
                    c * l.plane + y * l.row;
        auto *dst = a.ptr<float>(c * l.h + y);
        for (int x = 0; x < l.w; x++) {
          int type = t.properties.tensorType;
          float v = type == HB_DNN_TENSOR_TYPE_F32
                        ? reinterpret_cast<float *>(src)[x]
                    : type == HB_DNN_TENSOR_TYPE_S8
                        ? float(reinterpret_cast<int8_t *>(src)[x])
                    : type == HB_DNN_TENSOR_TYPE_S16
                        ? float(reinterpret_cast<int16_t *>(src)[x])
                        : float(reinterpret_cast<int32_t *>(src)[x]);
          // Float heads use zero offset and unit scale. Integer heads use the bound channel values.
          dst[x] = (v - l.zero[c]) * l.scale[c];
        }
      }
  }
  return heads;
}

static double sample(const cv::Mat &grid, int c, int x, int y) {
  // Map pixel centers to the stride-8 grid and replicate its border by clamping.
  double u = std::clamp((x + .5) / 8 - .5, 0., 79.),
         v = std::clamp((y + .5) / 8 - .5, 0., 59.);
  int i = int(u), j = int(v), r = std::min(i + 1, 79), b = std::min(j + 1, 59);
  double dx = u - i, dy = v - j;
  // Interpolate along x on each neighboring row, then blend those samples along y.
  auto row = [&](int yy) {
    auto ptr = grid.ptr<float>(60 * c + yy);
    return ptr[i] * (1 - dx) + ptr[r] * dx;
  };
  return row(j) * (1 - dy) + row(b) * dy;
}

Result XFeat::postprocess(const Heads &raw, cv::Size context) const {
  require(context.width > 0 && context.height > 0, "Invalid source size");
  for (int k = 0; k < 3; k++) {
    auto &m = raw[k];
    require(m.type() == CV_32F &&
                m.rows == 60 * (k == 0   ? 64
                                : k == 1 ? 65
                                         : 1) &&
                m.cols == 80 && cv::checkRange(m),
            "Invalid feature map");
  }
  // Normalize all 65 logits per cell, including background. Only the 64
  // foreground probabilities occupy pixels in the corresponding 8×8 patch.
  cv::Mat heat(480, 640, CV_64F), peak;
  for (int y = 0; y < 60; y++)
    for (int x = 0; x < 80; x++) {
      double p[65], mx = -INFINITY, total = 0;
      for (int k = 0; k < 65; k++)
        mx = std::max(mx, p[k] = raw[1].at<float>(60 * k + y, x));
      for (auto &v : p)
        total += (v = std::exp(v - mx));
      for (int k = 0; k < 64; k++)
        heat.at<double>(8 * y + k / 8, 8 * x + k % 8) = p[k] / total;
    }
  // The default 3×3 dilation gives the local maximum for non-maximum suppression.
  cv::dilate(heat, peak, cv::Mat());
  struct Candidate {
    int x, y;
    float score;
  };
  std::vector<Candidate> points;
  for (int y = 0; y < 480; y++)
    for (int x = 0; x < 640; x++) {
      double v = heat.at<double>(y, x);
      // Threshold the peak probability before weighting it by bilinear reliability.
      if (v >= .05 && v == peak.at<double>(y, x))
        points.push_back({x, y, float(v * sample(raw[2], 0, x, y))});
    }
  // Stable sorting preserves ascending y, then x, for equal scores.
  std::stable_sort(points.begin(), points.end(),
                   [](auto a, auto b) { return a.score > b.score; });
  Result result;
  for (auto [x, y, score] : points) {
    if (int(result.scores.size()) == limit)
      break;
    // Restore source pixels for output but sample descriptors at model coordinates.
    result.keypoints.emplace_back(float(double(x) * context.width / 640),
                                  float(double(y) * context.height / 480));
    result.scores.push_back(score);
    // Interpolate all 64 channels before L2 normalization so the vector matches the peak.
    double norm = 0, d[64];
    for (int c = 0; c < 64; c++) {
      d[c] = sample(raw[0], c, x, y);
      norm += d[c] * d[c];
    }
    // The norm floor keeps a zero vector finite and leaves it zero for the matcher.
    norm = std::max(std::sqrt(norm), 1e-12);
    auto &desc = result.descriptors.emplace_back();
    for (int c = 0; c < 64; c++)
      desc[c] = float(d[c] / norm);
  }
  return result;
}

Result XFeat::predict(const cv::Mat &bgr) {
  auto prepared = preprocess(bgr);
  auto raw = infer(prepared);
  return postprocess(raw, prepared.context);
}

namespace {
// One lane evaluates a complete descriptor pair in channel order. The
// product of two finite float32 values is exactly representable in float64.
constexpr int Rows = 4, Cols = 8, Channels = 64;
using Panel = std::array<std::array<double, Cols>, Channels>;
using Block = std::array<std::array<double, Cols>, Rows>;

Block similarities(const Result &a, int first, const Panel &panel) {
  Block dots{};
  const int count = std::min(Rows, int(a.descriptors.size()) - first);
#if defined(__aarch64__) && defined(__ARM_NEON)
  // Vectorize across descriptor pairs so each dot product keeps scalar channel order.
  float64x2_t sums[Rows][Cols / 2]{};
  for (int k = 0; k < Channels; ++k) {
    float64x2_t rhs[Cols / 2];
    for (int c = 0; c < Cols / 2; ++c)
      rhs[c] = vld1q_f64(panel[k].data() + 2 * c);
    for (int r = 0; r < Rows; ++r) {
      double lhs = a.descriptors[first + std::min(r, count - 1)][k];
      for (int c = 0; c < Cols / 2; ++c)
        sums[r][c] = vfmaq_n_f64(sums[r][c], rhs[c], lhs);
    }
  }
  for (int r = 0; r < count; ++r)
    for (int c = 0; c < Cols / 2; ++c)
      vst1q_f64(dots[r].data() + 2 * c, sums[r][c]);
#else
  for (int k = 0; k < Channels; ++k)
    for (int r = 0; r < count; ++r)
      for (int c = 0; c < Cols; ++c)
        dots[r][c] += double(a.descriptors[first + r][k]) * panel[k][c];
#endif
  return dots;
}
} // namespace

Matches match(const Result &a, const Result &b, double minCos,
              double threshold) {
  int n = a.descriptors.size(), m = b.descriptors.size();
  require(int(a.keypoints.size()) == n && int(b.keypoints.size()) == m &&
              minCos >= -1 && minCos <= 1 && std::isfinite(threshold) &&
              threshold > 0,
          "Invalid matching inputs");
  // A zero descriptor has no cosine direction and cannot claim a nearest neighbor.
  auto valid = [](const auto &d) {
    return std::any_of(d.begin(), d.end(), [](float v) { return v != 0; });
  };
  std::vector<unsigned char> useA(n), useB(m);
  std::transform(a.descriptors.begin(), a.descriptors.end(), useA.begin(),
                 valid);
  std::transform(b.descriptors.begin(), b.descriptors.end(), useB.begin(),
                 valid);
  std::vector<double> left(n, -INFINITY), right(m, -INFINITY);
  std::vector<int> li(n, -1), ri(m, -1);
  // Traverse both dimensions in ascending order so ties retain the first index.
  for (int j = 0; j < m; j += Cols) {
    const int width = std::min(Cols, m - j);
    // Group up to eight target descriptors by channel for reuse across reference rows.
    Panel panel{};
    for (int c = 0; c < width; ++c)
      for (int k = 0; k < Channels; ++k)
        panel[k][c] = b.descriptors[j + c][k];
    for (int i = 0; i < n; i += Rows) {
      auto dots = similarities(a, i, panel);
      for (int r = 0; r < std::min(Rows, n - i); ++r) {
        if (!useA[i + r])
          continue;
        for (int c = 0; c < width; ++c) {
          if (!useB[j + c])
            continue;
          // Update row and column maxima together without storing a full similarity matrix.
          double value = dots[r][c];
          if (value > left[i + r]) {
            left[i + r] = value;
            li[i + r] = j + c;
          }
          if (value > right[j + c]) {
            right[j + c] = value;
            ri[j + c] = i + r;
          }
        }
      }
    }
  }
  Matches out;
  for (int i = 0; i < n; i++) {
    int j = li[i];
    // Accept only reciprocal choices that meet the inclusive cosine cutoff.
    if (j < 0 || ri[j] != i || left[i] < minCos)
      continue;
    out.indices.emplace_back(i, j);
    out.cosines.push_back(left[i]);
    out.points0.push_back(a.keypoints[i]);
    out.points1.push_back(b.keypoints[j]);
  }
  // A planar homography needs at least four pairs in original pixel coordinates.
  if (out.indices.size() >= 4)
    out.homography = cv::findHomography(out.points0, out.points1, cv::RANSAC,
                                        threshold, out.inliers);
  if (out.homography.empty() || !cv::checkRange(out.homography) ||
      std::count(out.inliers.begin(), out.inliers.end(), 1) < 4) {
    // Preserve the matches on fit failure and mark every correspondence as an outlier.
    out.homography.release();
    out.inliers.assign(out.indices.size(), 0);
  }
  return out;
}
} // namespace xfeat
