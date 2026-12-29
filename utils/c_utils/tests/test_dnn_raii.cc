/*
 * Copyright (c) 2026, D-Robotics.
 * SPDX-License-Identifier: Apache-2.0
 */

// Host-only unit tests for utils/c_utils/inc/dnn_raii.hpp across both
// RDK X5 (TEST_DNN_X5) and RDK S-series UCP (TEST_DNN_UCP) SDK surfaces.

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <utility>

#define EXPECT(cond)                                                          \
  do {                                                                        \
    if (!(cond)) {                                                            \
      throw std::runtime_error("EXPECT failed: " #cond);                      \
    }                                                                         \
  } while (0)

// Minimal host-only mock SDK surface (NOT real vendor headers).
struct hbDNNTensorProperties {
  int32_t alignedByteSize;
};

using hbDNNHandle_t = void*;

constexpr int32_t HB_SYS_MEM_CACHE_CLEAN = 1;
constexpr int32_t HB_SYS_MEM_CACHE_INVALIDATE = 2;

namespace mock_sdk {
struct State {
  int init_calls = 0;
  int release_model_calls = 0;
  int alloc_calls = 0;
  int free_calls = 0;
  int clean_calls = 0;
  int invalidate_calls = 0;
  int infer_calls = 0;
  int submit_calls = 0;
  int wait_calls = 0;
  int release_task_calls = 0;

  int32_t next_init_rc = 0;
  int32_t next_alloc_rc = 0;
  bool alloc_sets_ptr_on_error = false;
  int32_t next_infer_rc = 0;
  int32_t next_wait_rc = 0;
  int32_t next_release_task_rc = 0;
  bool return_null_task = false;
};

State& state() {
  static State s;
  return s;
}

void reset() { state() = State{}; }
}  // namespace mock_sdk

#if defined(TEST_DNN_X5)
struct hbSysMem {
  void* virAddr;
};
struct hbDNNTensor {
  hbSysMem sysMem[4];
  hbDNNTensorProperties properties;
};
using hbPackedDNNHandle_t = void*;
using hbDNNTaskHandle_t = void*;
struct hbDNNInferCtrlParam {
  int32_t bpuCoreId;
};
#define HB_DNN_INITIALIZE_INFER_CTRL_PARAM(p) (*(p) = hbDNNInferCtrlParam{})

inline int32_t hbDNNInitializeFromFiles(hbPackedDNNHandle_t* handle,
                                        const char** /*files*/, int /*count*/) {
  auto& s = mock_sdk::state();
  ++s.init_calls;
  if (s.next_init_rc != 0) {
    return s.next_init_rc;
  }
  *handle = reinterpret_cast<void*>(0x1001);
  return 0;
}

inline int32_t hbDNNRelease(hbPackedDNNHandle_t handle) {
  EXPECT(handle != nullptr);
  ++mock_sdk::state().release_model_calls;
  return 0;
}

inline int32_t hbSysAllocCachedMem(hbSysMem* mem, int32_t size) {
  auto& s = mock_sdk::state();
  ++s.alloc_calls;
  if (s.next_alloc_rc != 0) {
    if (s.alloc_sets_ptr_on_error) {
      mem->virAddr = std::malloc(static_cast<size_t>(size));
    }
    return s.next_alloc_rc;
  }
  mem->virAddr = std::malloc(static_cast<size_t>(size));
  return 0;
}

inline int32_t hbSysFlushMem(hbSysMem* mem, int32_t flag) {
  EXPECT(mem->virAddr != nullptr);
  auto& s = mock_sdk::state();
  if (flag == HB_SYS_MEM_CACHE_CLEAN) {
    ++s.clean_calls;
  } else if (flag == HB_SYS_MEM_CACHE_INVALIDATE) {
    ++s.invalidate_calls;
  }
  return 0;
}

inline int32_t hbSysFreeMem(hbSysMem* mem) {
  ++mock_sdk::state().free_calls;
  std::free(mem->virAddr);
  mem->virAddr = nullptr;
  return 0;
}

inline int32_t hbDNNInfer(hbDNNTaskHandle_t* task, hbDNNTensor** /*out*/,
                          hbDNNTensor* /*in*/, hbDNNHandle_t /*model*/,
                          hbDNNInferCtrlParam* /*ctrl*/) {
  auto& s = mock_sdk::state();
  ++s.infer_calls;
  if (s.next_infer_rc != 0) {
    return s.next_infer_rc;
  }
  *task = s.return_null_task ? nullptr : reinterpret_cast<void*>(0x2002);
  return 0;
}

inline int32_t hbDNNWaitTaskDone(hbDNNTaskHandle_t task, int32_t /*timeout*/) {
  EXPECT(task != nullptr);
  auto& s = mock_sdk::state();
  ++s.wait_calls;
  return s.next_wait_rc;
}

inline int32_t hbDNNReleaseTask(hbDNNTaskHandle_t task) {
  EXPECT(task != nullptr);
  auto& s = mock_sdk::state();
  ++s.release_task_calls;
  return s.next_release_task_rc;
}

#elif defined(TEST_DNN_UCP)
struct hbUCPSysMem {
  void* virAddr;
};
struct hbDNNTensor {
  hbUCPSysMem sysMem;
  hbDNNTensorProperties properties;
};
using hbDNNPackedHandle_t = void*;
using hbUCPTaskHandle_t = void*;
struct hbUCPSchedParam {
  uint64_t backend;
};
#define HB_UCP_INITIALIZE_SCHED_PARAM(p) (*(p) = hbUCPSchedParam{})
constexpr uint64_t HB_UCP_BPU_CORE_ANY = 1ULL << 7;

inline int32_t hbDNNInitializeFromFiles(hbDNNPackedHandle_t* handle,
                                        const char** /*files*/, int /*count*/) {
  auto& s = mock_sdk::state();
  ++s.init_calls;
  if (s.next_init_rc != 0) {
    return s.next_init_rc;
  }
  *handle = reinterpret_cast<void*>(0x1001);
  return 0;
}

inline int32_t hbDNNRelease(hbDNNPackedHandle_t handle) {
  EXPECT(handle != nullptr);
  ++mock_sdk::state().release_model_calls;
  return 0;
}

inline int32_t hbUCPMallocCached(hbUCPSysMem* mem, int32_t size, int /*flags*/) {
  auto& s = mock_sdk::state();
  ++s.alloc_calls;
  if (s.next_alloc_rc != 0) {
    if (s.alloc_sets_ptr_on_error) {
      mem->virAddr = std::malloc(static_cast<size_t>(size));
    }
    return s.next_alloc_rc;
  }
  mem->virAddr = std::malloc(static_cast<size_t>(size));
  return 0;
}

inline int32_t hbUCPMemFlush(hbUCPSysMem* mem, int32_t flag) {
  EXPECT(mem->virAddr != nullptr);
  auto& s = mock_sdk::state();
  if (flag == HB_SYS_MEM_CACHE_CLEAN) {
    ++s.clean_calls;
  } else if (flag == HB_SYS_MEM_CACHE_INVALIDATE) {
    ++s.invalidate_calls;
  }
  return 0;
}

inline int32_t hbUCPFree(hbUCPSysMem* mem) {
  ++mock_sdk::state().free_calls;
  std::free(mem->virAddr);
  mem->virAddr = nullptr;
  return 0;
}

inline int32_t hbDNNInferV2(hbUCPTaskHandle_t* task, hbDNNTensor* /*out*/,
                            hbDNNTensor* /*in*/, hbDNNHandle_t /*model*/) {
  auto& s = mock_sdk::state();
  ++s.infer_calls;
  if (s.next_infer_rc != 0) {
    return s.next_infer_rc;
  }
  *task = s.return_null_task ? nullptr : reinterpret_cast<void*>(0x2002);
  return 0;
}

inline int32_t hbUCPSubmitTask(hbUCPTaskHandle_t task, hbUCPSchedParam* /*s*/) {
  EXPECT(task != nullptr);
  ++mock_sdk::state().submit_calls;
  return 0;
}

inline int32_t hbUCPWaitTaskDone(hbUCPTaskHandle_t task, int32_t /*timeout*/) {
  EXPECT(task != nullptr);
  auto& s = mock_sdk::state();
  ++s.wait_calls;
  return s.next_wait_rc;
}

inline int32_t hbUCPReleaseTask(hbUCPTaskHandle_t task) {
  EXPECT(task != nullptr);
  auto& s = mock_sdk::state();
  ++s.release_task_calls;
  return s.next_release_task_rc;
}
#else
#error "Compile with -DTEST_DNN_X5 or -DTEST_DNN_UCP"
#endif

#define RDK_DNN_SKIP_SDK_INCLUDES 1
#include "dnn_raii.hpp"

int main() {
  // 1. PackedModelOwner lifecycle & move semantics.
  mock_sdk::reset();
  {
    rdk::dnn::PackedModelOwner owner;
    owner.init_from_file("demo.bin");
    EXPECT(owner);
    rdk::dnn::PackedModelOwner moved(std::move(owner));
    EXPECT(!owner);
    EXPECT(moved);
  }
  EXPECT(mock_sdk::state().init_calls == 1);
  EXPECT(mock_sdk::state().release_model_calls == 1);

  // 2. TensorOwner allocation, cache clean/invalidate, move, and partial-error unwinding.
  mock_sdk::reset();
  {
    rdk::dnn::TensorOwner tensor;
    hbDNNTensorProperties props{64};
    EXPECT(tensor.allocate(props) == 0);
    EXPECT(tensor.allocated() && tensor.vir_addr() != nullptr);
    EXPECT(tensor.flush_clean() == 0);
    EXPECT(tensor.flush_invalidate() == 0);
    rdk::dnn::TensorOwner moved = std::move(tensor);
    EXPECT(!tensor.allocated());
    EXPECT(moved.allocated());
  }
  EXPECT(mock_sdk::state().alloc_calls == 1);
  EXPECT(mock_sdk::state().clean_calls == 1);
  EXPECT(mock_sdk::state().invalidate_calls == 1);
  EXPECT(mock_sdk::state().free_calls == 1);

  mock_sdk::reset();
  mock_sdk::state().next_alloc_rc = -7;
  mock_sdk::state().alloc_sets_ptr_on_error = true;
  {
    rdk::dnn::TensorOwner tensor;
    hbDNNTensorProperties props{32};
    EXPECT(tensor.allocate(props) == -7);
    EXPECT(tensor.allocated());
  }
  EXPECT(mock_sdk::state().free_calls == 1);

  // 3. infer_sync normal path and non-swallowed release failure.
  mock_sdk::reset();
  hbDNNTensor in{};
  hbDNNTensor out{};
  hbDNNHandle_t model = reinterpret_cast<void*>(0x3003);
  EXPECT(rdk::dnn::infer_sync(&out, &in, model) == 0);
  EXPECT(mock_sdk::state().infer_calls == 1);
  EXPECT(mock_sdk::state().wait_calls == 1);
  EXPECT(mock_sdk::state().release_task_calls == 1);

  // Release error must be surfaced when submit+wait succeeded.
  mock_sdk::reset();
  mock_sdk::state().next_release_task_rc = -42;
  EXPECT(rdk::dnn::infer_sync(&out, &in, model) == -42);
  EXPECT(mock_sdk::state().release_task_calls == 1);

  // Wait failure takes precedence while still releasing the task handle.
  mock_sdk::reset();
  mock_sdk::state().next_wait_rc = -11;
  mock_sdk::state().next_release_task_rc = -42;
  EXPECT(rdk::dnn::infer_sync(&out, &in, model) == -11);
  EXPECT(mock_sdk::state().release_task_calls == 1);

  // 4. TaskHandleOwner exception unwinding releases handle automatically.
  mock_sdk::reset();
  try {
    rdk::dnn::TaskHandleOwner guard(reinterpret_cast<void*>(0x4004));
    throw std::runtime_error("boom");
  } catch (const std::runtime_error&) {
  }
  EXPECT(mock_sdk::state().release_task_calls == 1);

  std::cout << "test_dnn_raii passed\n";
  return 0;
}
