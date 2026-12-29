// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#pragma once

// SDK-only transport. The X5 hbSys and S-series UCP stacks have different
// memory layouts and task submission APIs.
#include "tensor_ops.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <string>

// Stack selection relies on the packaged header layout: X5 images expose the
// hbSys layer as "dnn/hb_sys.h", while S-series images expose the UCP layer
// as "hb_ucp_sys.h" and ship no dnn/hb_sys.h. If a future S-series hobot-dnn
// package ever ships a compat "dnn/hb_sys.h", this probe would silently pick
// the X5 branch on S and fail to link; guard that combination explicitly.
#if defined(__has_include)
#if __has_include("dnn/hb_sys.h") || __has_include("hb_ucp_sys.h")
#include "dnn/hb_dnn.h"
// SDK doubles identify themselves in their private hb_dnn.h. A board may
// also expose the opposite stack through its system include directories.
#if defined(TEST_DNN_X5) && defined(TEST_DNN_UCP)
#error "conflicting DNN test doubles"
#elif __has_include("dnn/hb_sys.h") && __has_include("hb_ucp_sys.h") && \
    !defined(TEST_DNN_X5) && !defined(TEST_DNN_UCP)
#error "both hbSys and UCP layers are visible; stack selection is ambiguous"
#elif defined(TEST_DNN_X5) || (__has_include("dnn/hb_sys.h") && !defined(TEST_DNN_UCP))
#include "dnn/hb_sys.h"
#define YOLO_DNN_STACK_X5 1
#else
#include "hb_ucp.h"
#include "hb_ucp_sys.h"
#define YOLO_DNN_STACK_UCP 1
#endif
#endif
#endif

#ifndef YOLO_DNN_STACK_X5
#ifndef YOLO_DNN_STACK_UCP
#error "unsupported DNN stack: neither dnn/hb_sys.h nor hb_ucp_sys.h was found"
#endif
#endif

// The packed-handle typedef swaps word order between stacks.
#if defined(YOLO_DNN_STACK_X5)
typedef hbPackedDNNHandle_t yolo_packed_handle_t;
#else
typedef hbDNNPackedHandle_t yolo_packed_handle_t;
#endif

namespace yoloe::detail {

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

// RAII owner of the input tensors matching an InputPlan. Owns the sysMem
// allocations and uploads compact Y and interleaved UV planes.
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
  PackedModelOwner(const PackedModelOwner &) = delete;
  PackedModelOwner &operator=(const PackedModelOwner &) = delete;
  yolo_packed_handle_t handle = nullptr;
};

inline FloatOutputPlan bind_float_nhwc(const hbDNNTensorProperties& p) {
  if (p.validShape.numDimensions != 4 || p.alignedByteSize <= 0)
    throw std::invalid_argument(
        "Task output requires static rank-four geometry and allocation.");
  std::vector<int> shape(p.validShape.dimensionSize,
                         p.validShape.dimensionSize + 4);
  std::vector<size_t> strides(4);
#if defined(YOLO_DNN_STACK_X5)
  // hb_mapper tags dequantized Conv heads NHWC.  An exported NHWC transpose
  // after a non-Conv op (the SiLU that ends the YOLOv8/YOLO11 prototype
  // branch) keeps the NCHW tag although its shapes are already NHWC.  X5
  // buffers are dense over the aligned shape in the reported dimension order,
  // so both tags are read in that order, as the Python binding does; the
  // caller still matches every (H, W, C) role by shape.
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
template <class Plan>
class BasicTaskOutputs {
 public:
  BasicTaskOutputs() = default;
  BasicTaskOutputs(const BasicTaskOutputs&) = delete;
  BasicTaskOutputs& operator=(const BasicTaskOutputs&) = delete;
  ~BasicTaskOutputs() {
    for (size_t i = 0; i < tensors_.size(); ++i)
      if (allocated_[i]) YOLO_SYS_FREE(YOLO_SYS_MEM(tensors_[i]));
  }
  /// Build physical read plans with bind_plan and validate all roles before allocation.
  template <class Binder>
  void bind_with(hbDNNHandle_t model, int expected_count,
                 const std::function<void(const std::vector<OutputShape>&)>& validate,
                 Binder bind_plan) {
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
      plans_.push_back(bind_plan(tensors_[i].properties));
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
  /// Copy each bound output with its validated plan in physical output order.
  template <class Copier>
  std::vector<std::vector<float>> read_with(Copier copy_plan) {
    if (!bound_) throw std::invalid_argument("Task outputs are not bound.");
    std::vector<std::vector<float>> result;
    for (size_t i = 0; i < tensors_.size(); ++i) {
      if (!allocated_[i])
        throw std::invalid_argument("Task output not allocated.");
      check(YOLO_SYS_FLUSH(YOLO_SYS_MEM(tensors_[i]),
                           HB_SYS_MEM_CACHE_INVALIDATE),
            "Cannot invalidate task output cache.");
      result.push_back(copy_plan(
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
  std::vector<Plan> plans_;
};

} // namespace yoloe::detail
