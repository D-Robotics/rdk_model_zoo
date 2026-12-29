// Copyright (c) 2026, D-Robotics.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Private SDK boundary for the v7 segmentation model. The board target selects
// the memory layout and task API even when both SDKs are on the include path.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(YOLOV5_FAKE_SDK)
#include "fake_dnn.hpp"
#else
#include "dnn/hb_dnn.h"
#if defined(YOLO_DNN_STACK_X5)
#include "dnn/hb_sys.h"
#else
#include "hb_ucp.h"
#include "hb_ucp_sys.h"
#endif
#endif

namespace yolov5::backend {
#if defined(YOLO_DNN_STACK_X5)
using PackedHandle = hbPackedDNNHandle_t;
#elif defined(YOLO_DNN_STACK_UCP)
using PackedHandle = hbDNNPackedHandle_t;
#else
#error "Select the X5 or UCP stack for YOLOv5"
#endif

// ---------------------------------------------------------------------------
// Platform shims. X5 keeps sysMem as an array managed with hbSys* calls and
// runs hbDNNInfer with an infer-control parameter; S-series keeps a single
// hbUCPSysMem managed with hbUCP* calls and offers the simpler hbDNNInferV2.
// ---------------------------------------------------------------------------

#if defined(YOLO_DNN_STACK_X5)

#define YOLO_SYS_MEM(tensor) (&(tensor).sysMem[0])
#define YOLO_SYS_ALLOC_CACHED(mem, size) hbSysAllocCachedMem((mem), (size))
#define YOLO_SYS_FLUSH(mem, flag) hbSysFlushMem((mem), (flag))
#define YOLO_SYS_FREE(mem) hbSysFreeMem((mem))

#else // YOLO_DNN_STACK_UCP

#define YOLO_SYS_MEM(tensor) (&(tensor).sysMem)
#define YOLO_SYS_ALLOC_CACHED(mem, size) hbUCPMallocCached((mem), (size), 0)
#define YOLO_SYS_FLUSH(mem, flag) hbUCPMemFlush((mem), (flag))
#define YOLO_SYS_FREE(mem) hbUCPFree((mem))

#endif

// Synchronous inference across both stacks: submits the input tensor array,
// waits for completion and releases the task. Returns 0 on success.
int infer_sync(hbDNNTensor *outputs, hbDNNTensor *inputs, int input_count,
               hbDNNHandle_t model);

enum class InputProtocol { kUnknown, kPackedNv12, kSplitNv12 };

// Everything the preprocessing side needs to upload one frame.
struct InputPlan {
  InputProtocol protocol = InputProtocol::kUnknown;
  int input_w = 0;
  int input_h = 0;
  // Byte strides for the split protocol (properties.stride[1]); unused for
  // the packed protocol.
  int y_stride = 0;
  int uv_stride = 0;
};

// Inspects the model inputs and returns the detected protocol. `error`
// receives a human-readable reason when kUnknown is returned.
InputPlan probe_input_protocol(hbDNNHandle_t model, std::string *error);

// Own the SDK input buffers for one serial stream.
class Nv12Input {
public:
  Nv12Input() = default;
  ~Nv12Input() { release(); }

  Nv12Input(const Nv12Input &) = delete;
  Nv12Input &operator=(const Nv12Input &) = delete;

  // Queries the per-input tensor properties from `model` and allocates the
  // backing sysMem buffers.
  bool allocate(hbDNNHandle_t model, const InputPlan &plan);

  // Upload already interleaved compact planes, validating exact source lengths
  // and the allocation-bound plan before touching device memory.
  bool upload_planes(const InputPlan &plan, const uint8_t *y, size_t y_bytes,
                     const uint8_t *uv, size_t uv_bytes);

  // Tensor array to hand to infer_sync (length = input_count()).
  hbDNNTensor *tensors() { return tensors_; }
  int input_count() const { return input_count_; }

private:
  void release();

  hbDNNTensor tensors_[2];
  bool allocated_[2] = {false, false};
  int input_count_ = 0;
  InputPlan plan_;
  bool ready_ = false;
};

// Declare the model owner before tensor owners so tensors are released first.
class PackedModelOwner {
 public:
  PackedModelOwner() = default;
  ~PackedModelOwner() { if (handle) hbDNNRelease(handle); }
  PackedModelOwner(const PackedModelOwner&)=delete;
  PackedModelOwner& operator=(const PackedModelOwner&)=delete;
  PackedHandle handle=nullptr;
};

// Compact shape record used for output discovery.
struct OutputShape {
  OutputShape() = default;
  OutputShape(int h_value, int w_value, int c_value)
      : h(h_value), w(w_value), c(c_value) {}

  int h = 0;
  int w = 0;
  int c = 0;
};

// Returns the index of the unique output whose shape equals (h, w, c), or -1
// when no output matches. Mirrors the detect sample behaviour of rejecting
// ambiguous layouts.
inline int find_output_by_shape(const std::vector<OutputShape>& outputs,
                                int h, int w, int c) {
  int match = -1;
  for (size_t i = 0; i < outputs.size(); ++i) {
    const OutputShape& shape = outputs[i];
    if (shape.h == h && shape.w == w && shape.c == c) {
      if (match >= 0) return -1;
      match = static_cast<int>(i);
    }
  }
  return match;
}

// ---------------------------------------------------------------------------
// Stride-validated compact FLOAT32 output copies (pure, host-testable).
// ---------------------------------------------------------------------------

struct FloatOutputPlan {
  OutputShape shape;
  size_t row_bytes, cell_bytes, required_bytes;
};
inline size_t checked_span(size_t step, size_t count, size_t tail,
                           size_t limit) {
  if (tail > limit || (count && step > (limit - tail) / count))
    throw std::invalid_argument("Output strides exceed physical allocation.");
  return step * count + tail;
}
inline FloatOutputPlan nhwc_float_plan(const std::vector<int>& shape,
                                       const std::vector<size_t>& strides,
                                       size_t bytes, bool float32, bool none) {
  if (!float32 || !none || shape.size() != 4 || strides.size() != 4 ||
      shape[0] != 1 || shape[1] <= 0 || shape[2] <= 0 || shape[3] <= 0 ||
      strides[3] != sizeof(float))
    throw std::invalid_argument(
        "Expected batch-one unquantized FLOAT32 NHWC output.");
  size_t cell = checked_span(sizeof(float), shape[3], 0, bytes);
  if (strides[2] < cell || strides[2] % sizeof(float) ||
      strides[1] % sizeof(float))
    throw std::invalid_argument("Invalid output cell/row stride.");
  size_t row = checked_span(strides[2], shape[2] - 1, cell, bytes);
  if (strides[1] < row) throw std::invalid_argument("Overlapping output rows.");
  size_t required = checked_span(strides[1], shape[1] - 1, row, bytes);
  return {{shape[1], shape[2], shape[3]}, strides[1], strides[2], required};
}
inline std::vector<float> copy_float_output(const void* data, size_t bytes,
                                            const FloatOutputPlan& plan) {
  // Revalidate even when called with a caller-constructed plan.
  auto validated =
      nhwc_float_plan({1, plan.shape.h, plan.shape.w, plan.shape.c},
                      {bytes, plan.row_bytes, plan.cell_bytes, sizeof(float)},
                      bytes, true, true);
  if (!data || validated.required_bytes != plan.required_bytes)
    throw std::invalid_argument("Invalid output buffer or plan.");
  std::vector<float> result;
  result.reserve(static_cast<size_t>(plan.shape.h) * plan.shape.w *
                 plan.shape.c);
  const auto* memory = static_cast<const unsigned char*>(data);
  for (int y = 0; y < plan.shape.h; ++y)
    for (int x = 0; x < plan.shape.w; ++x)
      for (int c = 0; c < plan.shape.c; ++c) {
        float value;
        std::memcpy(&value,
                    memory + y * plan.row_bytes + x * plan.cell_bytes +
                        c * sizeof(float),
                    sizeof(float));
        if (!std::isfinite(value))
          throw std::invalid_argument("Output contains nonfinite values.");
        result.push_back(value);
      }
  return result;
}
inline FloatOutputPlan bind_float_nhwc(const hbDNNTensorProperties& p) {
  if (p.validShape.numDimensions != 4 || p.alignedByteSize <= 0)
    throw std::invalid_argument(
        "Task output requires static rank-four geometry and allocation.");
  std::vector<int> shape(p.validShape.dimensionSize,
                         p.validShape.dimensionSize + 4);
  std::vector<size_t> strides(4);
#if defined(YOLO_DNN_STACK_X5)
  // The channel order is fixed by the four logical shapes. X5 expresses
  // padding through aligned dimensions even when the layout tag is NCHW.
  if ((p.tensorLayout != HB_DNN_LAYOUT_NHWC && p.tensorLayout != HB_DNN_LAYOUT_NCHW) ||
      p.alignedShape.numDimensions != 4)
    throw std::invalid_argument("Task output requires NHWC aligned geometry.");
  size_t step = sizeof(float);
  for (int i = 3; i >= 0; --i) {
    int extent = p.alignedShape.dimensionSize[i];
    if (extent <= 0 || extent < shape[i] ||
        step > std::numeric_limits<size_t>::max() / static_cast<size_t>(extent))
      throw std::invalid_argument("Invalid task output aligned shape.");
    strides[i] = step;
    step *= extent;
  }
  if (step > static_cast<size_t>(p.alignedByteSize))
    throw std::invalid_argument("Aligned shape exceeds allocation.");
#else
  for (int i = 0; i < 4; ++i) {
    if (p.stride[i] <= 0)
      throw std::invalid_argument(
          "Task output needs positive physical strides.");
    strides[i] = static_cast<size_t>(p.stride[i]);
  }
#endif
  return nhwc_float_plan(shape, strides, static_cast<size_t>(p.alignedByteSize),
                         p.tensorType == HB_DNN_TENSOR_TYPE_F32,
                         p.quantiType == NONE);
}
// Owns every acquired allocation. Bind before allocate; results are copied
// after successful inference/cache invalidation so decoders see compact finite
// NHWC.
class TaskOutputs {
 public:
  TaskOutputs() = default;
  TaskOutputs(const TaskOutputs&) = delete;
  TaskOutputs& operator=(const TaskOutputs&) = delete;
  ~TaskOutputs() {
    for (size_t i = 0; i < tensors_.size(); ++i)
      if (allocated_[i]) YOLO_SYS_FREE(YOLO_SYS_MEM(tensors_[i]));
  }
  /// Bind FLOAT32 NHWC outputs after validating task roles and storage bounds.
  void bind(hbDNNHandle_t model, int expected_count,
            const std::function<void(const std::vector<OutputShape>&)>& validate) {
    if (!validate || expected_count <= 0 || expected_count > 64)
      throw std::invalid_argument("Provide bounded output count and semantic validator.");
    if (!tensors_.empty())
      throw std::invalid_argument("Task outputs already bound.");
    int32_t count = 0;
    check(hbDNNGetOutputCount(&count, model), "Cannot query output count.");
    if (count != expected_count)
      throw std::invalid_argument("Unexpected task output count.");
    allocated_.assign(count, false);
    tensors_.resize(count);
    std::vector<OutputShape> shapes;
    for (int i = 0; i < count; ++i) {
      std::memset(&tensors_[i], 0, sizeof(hbDNNTensor));
      check(hbDNNGetOutputTensorProperties(&tensors_[i].properties, model, i),
            "Cannot query output descriptor.");
      plans_.push_back(bind_float_nhwc(tensors_[i].properties));
      shapes.push_back(plans_.back().shape);
    }
    validate(shapes);
    bound_ = true;
  }
  void allocate() {
    if (!bound_ || plans_.size() != tensors_.size() || plans_.empty())
      throw std::invalid_argument("Bind task outputs before allocation.");
    for (size_t i = 0; i < tensors_.size(); ++i) {
      if (allocated_[i])
        throw std::invalid_argument("Task output already allocated.");
      const int rc = YOLO_SYS_ALLOC_CACHED(YOLO_SYS_MEM(tensors_[i]),
                                           tensors_[i].properties.alignedByteSize);
      // The SDK can return an acquired allocation alongside an error code.
      // Record ownership before the error check to unwind partial allocation.
      allocated_[i] = YOLO_SYS_MEM(tensors_[i])->virAddr != nullptr;
      check(rc != 0 ? rc : (allocated_[i] ? 0 : -1),
            "Cannot allocate task output.");
    }
  }
  /// Borrow output descriptors for submission while this owner remains alive.
  hbDNNTensor* tensors() { return tensors_.data(); }
  /// Copy FLOAT32 outputs into independently owned vectors.
  std::vector<std::vector<float>> read() {
    if (!bound_) throw std::invalid_argument("Task outputs are not bound.");
    std::vector<std::vector<float>> result;
    for (size_t i = 0; i < tensors_.size(); ++i) {
      if (!allocated_[i])
        throw std::invalid_argument("Task output not allocated.");
      check(YOLO_SYS_FLUSH(YOLO_SYS_MEM(tensors_[i]),
                           HB_SYS_MEM_CACHE_INVALIDATE),
            "Cannot invalidate task output cache.");
      result.push_back(copy_float_output(
          YOLO_SYS_MEM(tensors_[i])->virAddr,
          static_cast<size_t>(tensors_[i].properties.alignedByteSize),
          plans_[i]));
    }
    return result;
  }

 private:
  static void check(int rc, const char* message) {
    if (rc) throw std::runtime_error(message);
  }
  bool bound_ = false;
  std::vector<hbDNNTensor> tensors_;
  std::vector<bool> allocated_;
  std::vector<FloatOutputPlan> plans_;
};

}  // namespace yolov5::backend
