// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include <hobot/dnn/hb_dnn.h>
#include <hobot/hb_ucp.h>
#include <stdexcept>

namespace hand {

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
  ~Task() {
    if (task)
      hbUCPReleaseTask(task);
  }
  void run(hbDNNHandle_t model, hbDNNTensor *in, hbDNNTensor *out) {
    hbUCPSchedParam schedule;
    HB_UCP_INITIALIZE_SCHED_PARAM(&schedule);
    // Let UCP choose a BPU core, then wait before the CPU reads the outputs.
    schedule.backend = HB_UCP_BPU_CORE_ANY;
    if (hbDNNInferV2(&task, out, in, model) ||
        hbUCPSubmitTask(task, &schedule) || hbUCPWaitTaskDone(task, 0))
      throw std::runtime_error("UCP inference failed");
    // Disarm the destructor before checking release to avoid a second release.
    auto done = task;
    task = nullptr;
    if (hbUCPReleaseTask(done))
      throw std::runtime_error("Task release failed");
  }
};
} // namespace hand
#include "backend.hpp"
