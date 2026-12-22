// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include <dnn/hb_dnn.h>
#include <dnn/hb_sys.h>
#include <stdexcept>
namespace hand {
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
  ~Task() {
    if (task)
      hbDNNReleaseTask(task);
  }
  void run(hbDNNHandle_t model, hbDNNTensor *in, hbDNNTensor *out) {
    hbDNNInferCtrlParam ctrl;
    HB_DNN_INITIALIZE_INFER_CTRL_PARAM(&ctrl);
    if (hbDNNInfer(&task, &out, in, model, &ctrl) || hbDNNWaitTaskDone(task, 0))
      throw std::runtime_error("HB-DNN inference failed");
    auto done = task;
    task = nullptr;
    if (hbDNNReleaseTask(done))
      throw std::runtime_error("Task release failed");
  }
};
} // namespace hand
#include "backend.hpp"
