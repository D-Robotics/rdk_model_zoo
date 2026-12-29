// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
// RDK X5 HB-DNN memory allocation, cache flush, and task execution adapter.

#include <dnn/hb_dnn.h>
#include <dnn/hb_sys.h>
#include <stdexcept>

namespace ds {

using Pack = hbPackedDNNHandle_t;

// Return the X5 cached sysMem descriptor for one tensor.
static auto memory(hbDNNTensor &tensor) { return &tensor.sysMem[0]; }

static int allocate(hbDNNTensor &tensor, int bytes) {
  return hbSysAllocCachedMem(memory(tensor), bytes);
}

static void release(hbDNNTensor &tensor) { hbSysFreeMem(memory(tensor)); }

static int flush(hbDNNTensor &tensor, bool is_input) {
  return hbSysFlushMem(memory(tensor), is_input
                                           ? HB_SYS_MEM_CACHE_CLEAN
                                           : HB_SYS_MEM_CACHE_INVALIDATE);
}

// RAII wrapper guaranteeing X5 task handles are released exactly once.
struct Task {
  hbDNNTaskHandle_t task{};

  ~Task() {
    if (task) {
      hbDNNReleaseTask(task);
    }
  }

  void run(hbDNNHandle_t model, hbDNNTensor *inputs, hbDNNTensor *outputs) {
    hbDNNInferCtrlParam ctrl;
    HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
    if (hbDNNInfer(&task, &outputs, inputs, model, &ctrl) ||
        hbDNNWaitTaskDone(task, 0)) {
      throw std::runtime_error("HB-DNN inference failed");
    }
  }
};

} // namespace ds

#include "backend.hpp"
