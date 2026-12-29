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

// Header-only RAII wrappers and synchronous inference helpers for both
// RDK X5 (hbSys / hbDNNInfer) and RDK S-series UCP (hbUCP / hbDNNInferV2).
//
// Usage:
//   - Define RDK_DNN_STACK_X5 or RDK_DNN_STACK_UCP (or TEST_DNN_X5 /
//     TEST_DNN_UCP in host mock tests), or let __has_include select the
//     installed SDK headers automatically.
//   - Declare PackedModelOwner before TensorOwner members so device tensors
//     are freed before the packed model handle is released.

#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(TEST_DNN_X5) && defined(TEST_DNN_UCP)
#error "Conflicting DNN test macros: both TEST_DNN_X5 and TEST_DNN_UCP are defined"
#endif

#if defined(RDK_DNN_STACK_X5) && defined(RDK_DNN_STACK_UCP)
#error "Conflicting DNN stack macros: both RDK_DNN_STACK_X5 and RDK_DNN_STACK_UCP are defined"
#endif

#if defined(TEST_DNN_X5) && !defined(RDK_DNN_STACK_X5)
#define RDK_DNN_STACK_X5 1
#endif

#if defined(TEST_DNN_UCP) && !defined(RDK_DNN_STACK_UCP)
#define RDK_DNN_STACK_UCP 1
#endif

#if !defined(RDK_DNN_SKIP_SDK_INCLUDES)
#if defined(RDK_DNN_STACK_X5)
#include "dnn/hb_dnn.h"
#include "dnn/hb_sys.h"
#elif defined(RDK_DNN_STACK_UCP)
#if defined(__has_include)
#if __has_include("hobot/dnn/hb_dnn.h")
#include "hobot/dnn/hb_dnn.h"
#else
#include "dnn/hb_dnn.h"
#endif
#if __has_include("hobot/hb_ucp.h")
#include "hobot/hb_ucp.h"
#else
#include "hb_ucp.h"
#endif
#if __has_include("hobot/hb_ucp_sys.h")
#include "hobot/hb_ucp_sys.h"
#elif __has_include("hb_ucp_sys.h")
#include "hb_ucp_sys.h"
#endif
#else
#include "hobot/dnn/hb_dnn.h"
#include "hobot/hb_ucp.h"
#include "hobot/hb_ucp_sys.h"
#endif
#elif defined(__has_include)
#if __has_include("dnn/hb_sys.h") && \
    (__has_include("hb_ucp_sys.h") || __has_include("hobot/hb_ucp_sys.h"))
#error "Ambiguous DNN stack: define RDK_DNN_STACK_X5 or RDK_DNN_STACK_UCP"
#elif __has_include("dnn/hb_sys.h")
#define RDK_DNN_STACK_X5 1
#include "dnn/hb_dnn.h"
#include "dnn/hb_sys.h"
#elif __has_include("hobot/hb_ucp.h")
#define RDK_DNN_STACK_UCP 1
#include "hobot/dnn/hb_dnn.h"
#include "hobot/hb_ucp.h"
#if __has_include("hobot/hb_ucp_sys.h")
#include "hobot/hb_ucp_sys.h"
#endif
#elif __has_include("hb_ucp.h")
#define RDK_DNN_STACK_UCP 1
#include "dnn/hb_dnn.h"
#include "hb_ucp.h"
#if __has_include("hb_ucp_sys.h")
#include "hb_ucp_sys.h"
#endif
#endif
#endif
#endif  // !defined(RDK_DNN_SKIP_SDK_INCLUDES)

#if !defined(RDK_DNN_STACK_X5) && !defined(RDK_DNN_STACK_UCP)
#error "Unsupported DNN stack: neither X5 (dnn/hb_sys.h) nor UCP (hb_ucp.h) was found"
#endif

namespace rdk::dnn {

#if defined(RDK_DNN_STACK_X5)
using PackedHandle = hbPackedDNNHandle_t;
using TaskHandle = hbDNNTaskHandle_t;
using SysMem = hbSysMem;
#else
using PackedHandle = hbDNNPackedHandle_t;
using TaskHandle = hbUCPTaskHandle_t;
using SysMem = hbUCPSysMem;
#endif

// Throw std::runtime_error when an HB-DNN or HB-UCP status code is non-zero.
inline void check_status(int32_t status, const char* context) {
  if (status != 0) {
    throw std::runtime_error(std::string(context) + " failed (code=" +
                             std::to_string(status) + ")");
  }
}

// Access the primary device-visible memory descriptor across X5 and S-series.
inline SysMem* sys_mem(hbDNNTensor& tensor) noexcept {
#if defined(RDK_DNN_STACK_X5)
  return &tensor.sysMem[0];
#else
  return &tensor.sysMem;
#endif
}

inline const SysMem* sys_mem(const hbDNNTensor& tensor) noexcept {
#if defined(RDK_DNN_STACK_X5)
  return &tensor.sysMem[0];
#else
  return &tensor.sysMem;
#endif
}

inline int32_t alloc_cached(SysMem* mem, int32_t byte_size) {
#if defined(RDK_DNN_STACK_X5)
  return hbSysAllocCachedMem(mem, byte_size);
#else
  return hbUCPMallocCached(mem, byte_size, 0);
#endif
}

inline int32_t flush_mem(SysMem* mem, int32_t flag) {
#if defined(RDK_DNN_STACK_X5)
  return hbSysFlushMem(mem, flag);
#else
  return hbUCPMemFlush(mem, flag);
#endif
}

inline int32_t free_mem(SysMem* mem) {
#if defined(RDK_DNN_STACK_X5)
  return hbSysFreeMem(mem);
#else
  return hbUCPFree(mem);
#endif
}

inline int32_t release_task(TaskHandle handle) {
#if defined(RDK_DNN_STACK_X5)
  return hbDNNReleaseTask(handle);
#else
  return hbUCPReleaseTask(handle);
#endif
}

// Move-only RAII owner for a packed BPU model handle.
class PackedModelOwner {
 public:
  PackedModelOwner() = default;
  ~PackedModelOwner() noexcept {
    if (handle_ != nullptr) {
      static_cast<void>(hbDNNRelease(handle_));
    }
  }

  PackedModelOwner(const PackedModelOwner&) = delete;
  PackedModelOwner& operator=(const PackedModelOwner&) = delete;

  PackedModelOwner(PackedModelOwner&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}

  PackedModelOwner& operator=(PackedModelOwner&& other) noexcept {
    if (this != &other) {
      if (handle_ != nullptr) {
        static_cast<void>(hbDNNRelease(handle_));
      }
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }

  // Initialize from one model file path; throws on failure.
  void init_from_file(const char* path) {
    if (handle_ != nullptr) {
      throw std::logic_error("PackedModelOwner is already initialized");
    }
    if (path == nullptr || path[0] == '\0') {
      throw std::invalid_argument("Model file path must be non-empty");
    }
    const char* files[1] = {path};
    const int32_t rc = hbDNNInitializeFromFiles(&handle_, files, 1);
    check_status(rc, "hbDNNInitializeFromFiles");
  }

  // Explicitly release the packed handle and return the SDK status code.
  int32_t release() noexcept {
    if (handle_ == nullptr) {
      return 0;
    }
    PackedHandle current = std::exchange(handle_, nullptr);
    return hbDNNRelease(current);
  }

  PackedHandle get() const noexcept { return handle_; }
  PackedHandle* ptr() noexcept { return &handle_; }
  explicit operator bool() const noexcept { return handle_ != nullptr; }

 private:
  PackedHandle handle_ = nullptr;
};

// Move-only RAII owner for an inference task handle.
// Call release() on the normal path to inspect the release status; the
// destructor guarantees cleanup if an exception unwinds earlier.
class TaskHandleOwner {
 public:
  TaskHandleOwner() = default;
  explicit TaskHandleOwner(TaskHandle handle) noexcept : handle_(handle) {}

  ~TaskHandleOwner() noexcept {
    if (handle_ != nullptr) {
      static_cast<void>(release_task(handle_));
    }
  }

  TaskHandleOwner(const TaskHandleOwner&) = delete;
  TaskHandleOwner& operator=(const TaskHandleOwner&) = delete;

  TaskHandleOwner(TaskHandleOwner&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}

  TaskHandleOwner& operator=(TaskHandleOwner&& other) noexcept {
    if (this != &other) {
      if (handle_ != nullptr) {
        static_cast<void>(release_task(handle_));
      }
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }

  int32_t release() noexcept {
    if (handle_ == nullptr) {
      return 0;
    }
    TaskHandle current = std::exchange(handle_, nullptr);
    return release_task(current);
  }

  TaskHandle get() const noexcept { return handle_; }
  TaskHandle* ptr() noexcept { return &handle_; }
  explicit operator bool() const noexcept { return handle_ != nullptr; }

 private:
  TaskHandle handle_ = nullptr;
};

// Move-only RAII owner for one cached BPU hbDNNTensor buffer.
class TensorOwner {
 public:
  TensorOwner() noexcept { std::memset(&tensor_, 0, sizeof(tensor_)); }

  ~TensorOwner() noexcept { static_cast<void>(release()); }

  TensorOwner(const TensorOwner&) = delete;
  TensorOwner& operator=(const TensorOwner&) = delete;

  TensorOwner(TensorOwner&& other) noexcept
      : tensor_(other.tensor_),
        allocated_(std::exchange(other.allocated_, false)) {
    std::memset(&other.tensor_, 0, sizeof(other.tensor_));
  }

  TensorOwner& operator=(TensorOwner&& other) noexcept {
    if (this != &other) {
      static_cast<void>(release());
      tensor_ = other.tensor_;
      allocated_ = std::exchange(other.allocated_, false);
      std::memset(&other.tensor_, 0, sizeof(other.tensor_));
    }
    return *this;
  }

  // Allocate cached device memory matching properties.alignedByteSize (or an
  // explicit positive byte_size override when alignedByteSize is unset).
  int32_t allocate(const hbDNNTensorProperties& properties,
                   int32_t byte_size = 0) noexcept {
    if (allocated_) {
      return -1;
    }
    const int32_t bytes = byte_size > 0 ? byte_size : properties.alignedByteSize;
    if (bytes <= 0) {
      return -1;
    }
    std::memset(&tensor_, 0, sizeof(tensor_));
    tensor_.properties = properties;
    SysMem* mem = sys_mem(tensor_);
    const int32_t rc = alloc_cached(mem, bytes);
    // Record ownership before checking rc in case the SDK populated virAddr
    // on a partial failure so unwinding still frees the buffer.
    allocated_ = (mem->virAddr != nullptr);
    if (rc != 0) {
      return rc;
    }
    return allocated_ ? 0 : -1;
  }

  int32_t flush_clean() noexcept {
    if (!allocated_) {
      return -1;
    }
    return flush_mem(sys_mem(tensor_), HB_SYS_MEM_CACHE_CLEAN);
  }

  int32_t flush_invalidate() noexcept {
    if (!allocated_) {
      return -1;
    }
    return flush_mem(sys_mem(tensor_), HB_SYS_MEM_CACHE_INVALIDATE);
  }

  int32_t release() noexcept {
    if (!allocated_) {
      return 0;
    }
    allocated_ = false;
    SysMem* mem = sys_mem(tensor_);
    const int32_t rc = free_mem(mem);
    std::memset(&tensor_, 0, sizeof(tensor_));
    return rc;
  }

  hbDNNTensor& tensor() noexcept { return tensor_; }
  const hbDNNTensor& tensor() const noexcept { return tensor_; }
  void* vir_addr() noexcept { return allocated_ ? sys_mem(tensor_)->virAddr : nullptr; }
  const void* vir_addr() const noexcept {
    return allocated_ ? sys_mem(tensor_)->virAddr : nullptr;
  }
  bool allocated() const noexcept { return allocated_; }

 private:
  hbDNNTensor tensor_{};
  bool allocated_ = false;
};

// Submit a synchronous BPU inference across X5 or S-series UCP and surface
// both execution errors and task-release errors cleanly.
inline int32_t infer_sync(hbDNNTensor* outputs, hbDNNTensor* inputs,
                          hbDNNHandle_t model, int32_t timeout_ms = 0) {
  if (outputs == nullptr || inputs == nullptr || model == nullptr) {
    return -1;
  }
  TaskHandleOwner task;
#if defined(RDK_DNN_STACK_X5)
  hbDNNInferCtrlParam ctrl;
  HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
  hbDNNTensor* output_ptr = outputs;
  int32_t status = hbDNNInfer(task.ptr(), &output_ptr, inputs, model, &ctrl);
  if (status == 0) {
    status = task ? hbDNNWaitTaskDone(task.get(), timeout_ms) : -1;
  }
#else
  int32_t status = hbDNNInferV2(task.ptr(), outputs, inputs, model);
  if (status == 0 && !task) {
    status = -1;
  }
  if (status == 0) {
    hbUCPSchedParam sched;
    HB_UCP_INITIALIZE_SCHED_PARAM(&sched);
    sched.backend = HB_UCP_BPU_CORE_ANY;
    status = hbUCPSubmitTask(task.get(), &sched);
    if (status == 0) {
      status = hbUCPWaitTaskDone(task.get(), timeout_ms);
    }
  }
#endif
  const int32_t release_rc = task.release();
  return status != 0 ? status : release_rc;
}

}  // namespace rdk::dnn
