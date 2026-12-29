/*
 * Copyright (c) 2026, D-Robotics.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef YOLO26_REID_BACKEND_HPP_
#define YOLO26_REID_BACKEND_HPP_

#include "reid.hpp"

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
#elif __has_include("dnn/hb_sys.h") && __has_include("hb_ucp_sys.h") &&        \
                                                     !defined(TEST_DNN_X5) &&  \
                                                     !defined(TEST_DNN_UCP)
#error "both hbSys and UCP layers are visible; stack selection is ambiguous"
#elif defined(TEST_DNN_X5) ||                                                  \
    (__has_include("dnn/hb_sys.h") && !defined(TEST_DNN_UCP))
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

#if defined(RDK_EXPECT_X5) && !defined(YOLO_DNN_STACK_X5)
#error "X5 requires the hbSys SDK"
#elif defined(RDK_EXPECT_UCP) && !defined(YOLO_DNN_STACK_UCP)
#error "S boards require the UCP SDK"
#endif

// The packed-handle typedef swaps word order between stacks.
#if defined(YOLO_DNN_STACK_X5)
typedef hbPackedDNNHandle_t yolo_packed_handle_t;
#else
typedef hbDNNPackedHandle_t yolo_packed_handle_t;
#endif

namespace yolo {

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

/** Submit, wait and release a single NV12 inference task. */
int infer_sync(hbDNNTensor *outputs, hbDNNTensor *inputs, int input_count,
               hbDNNHandle_t model);

enum class InputProtocol { kUnknown, kPackedNv12, kSplitNv12 };

/** Width and height in pixels, plus row strides in bytes for split NV12. */
struct InputPlan {
  InputProtocol protocol = InputProtocol::kUnknown;
  int input_w = 0;
  int input_h = 0;
  // Byte strides for the split protocol (properties.stride[1]); unused for
  // the packed protocol.
  int y_stride = 0;
  int uv_stride = 0;
};

/** Inspect physical NV12 shapes and report unsupported protocols. */
InputPlan probe_input_protocol(hbDNNHandle_t model, std::string *error);

/** Own cached device buffers for one packed or split NV12 input. */
class Nv12Input {
public:
  Nv12Input() = default;
  ~Nv12Input() { release(); }

  Nv12Input(const Nv12Input &) = delete;
  Nv12Input &operator=(const Nv12Input &) = delete;

  /** Allocate buffers after a second descriptor check. */
  bool allocate(hbDNNHandle_t model, const InputPlan &plan);

  /** Validate and upload compact Y and interleaved UV planes. */
  bool upload_planes(const InputPlan &plan, const uint8_t *y, size_t y_bytes,
                     const uint8_t *uv, size_t uv_bytes);

  /** Borrow the input array for synchronous execution. */
  hbDNNTensor *tensors() { return tensors_; }
  /** Return the number of physical inputs. */
  int input_count() const { return input_count_; }

private:
  void release();

  hbDNNTensor tensors_[2];
  bool allocated_[2] = {false, false};
  int input_count_ = 0;
  InputPlan plan_;
  bool ready_ = false;
};

/** Own the packed graph until all associated tensor owners are destroyed. */
class PackedModelOwner {
public:
  PackedModelOwner() = default;
  ~PackedModelOwner() {
    if (handle)
      hbDNNRelease(handle);
  }
  PackedModelOwner(const PackedModelOwner &) = delete;
  PackedModelOwner &operator=(const PackedModelOwner &) = delete;
  yolo_packed_handle_t handle = nullptr;
};

/** Release the cached output allocation when its stream is destroyed. */
class OutputTensorOwner {
public:
  OutputTensorOwner() { std::memset(&tensor, 0, sizeof(tensor)); }
  ~OutputTensorOwner() {
    if (allocated_)
      YOLO_SYS_FREE(YOLO_SYS_MEM(tensor));
  }
  OutputTensorOwner(const OutputTensorOwner &) = delete;
  OutputTensorOwner &operator=(const OutputTensorOwner &) = delete;
  /** Allocate cached storage for the validated output. */
  int allocate(const hbDNNTensorProperties &properties) {
    if (allocated_ || properties.alignedByteSize <= 0)
      return -1;
    tensor.properties = properties;
    const int rc =
        YOLO_SYS_ALLOC_CACHED(YOLO_SYS_MEM(tensor), properties.alignedByteSize);
    // Some failing SDK calls still return an acquired allocation. Own it so
    // constructor unwinding releases it; a successful null allocation is
    // invalid.
    allocated_ = YOLO_SYS_MEM(tensor)->virAddr != nullptr;
    return rc != 0 ? rc : (allocated_ ? 0 : -1);
  }
  hbDNNTensor tensor;

private:
  bool allocated_ = false;
};

} // namespace yolo
#endif
