// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
// RDK S100/S600 DNN + UCP memory allocation, cache flush, and task adapter.

#include <hobot/dnn/hb_dnn.h>
#include <hobot/hb_ucp.h>
#include <stdexcept>

namespace ds {

using Pack = hbDNNPackedHandle_t;

// Return the S-series UCP sysMem descriptor for one tensor.
static auto memory(hbDNNTensor &tensor) { return &tensor.sysMem; }

static int allocate(hbDNNTensor &tensor, int bytes) {
  return hbUCPMallocCached(memory(tensor), bytes, 0);
}

static void release(hbDNNTensor &tensor) { hbUCPFree(memory(tensor)); }

static int flush(hbDNNTensor &tensor, bool is_input) {
  return hbUCPMemFlush(memory(tensor), is_input
                                           ? HB_SYS_MEM_CACHE_CLEAN
                                           : HB_SYS_MEM_CACHE_INVALIDATE);
}

// RAII wrapper guaranteeing UCP task handles are released exactly once.
struct Task {
  hbUCPTaskHandle_t task{};

  ~Task() {
    if (task) {
      hbUCPReleaseTask(task);
    }
  }

  void run(hbDNNHandle_t model, hbDNNTensor *inputs, hbDNNTensor *outputs) {
    hbUCPSchedParam schedule;
    HB_UCP_INITIALIZE_SCHED_PARAM(&schedule);
    schedule.backend = HB_UCP_BPU_CORE_ANY;
    if (hbDNNInferV2(&task, outputs, inputs, model) ||
        hbUCPSubmitTask(task, &schedule) || hbUCPWaitTaskDone(task, 0)) {
      throw std::runtime_error("UCP inference failed");
    }
  }
};

} // namespace ds

#include "backend.hpp"
