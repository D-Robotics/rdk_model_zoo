// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common.hpp"

constexpr int HB_BPU_CORE_ANY = 0, HB_BPU_CORE_0 = 1;
struct hbDNNInferCtrlParam {
    int bpuCoreId;
};
#define HB_DNN_INITIALIZE_INFER_CTRL_PARAM(p) (*(p) = {})
inline int hbSysAllocCachedMem(Memory *memory, int size) { return allocate(memory, size); }
inline int hbSysFreeMem(Memory *memory) { return release(memory); }
inline int hbSysFlushMem(Memory *, int) { return 0; }
inline int hbDNNInfer(void **task, hbDNNTensor **out, hbDNNTensor *in, void *,
                      hbDNNInferCtrlParam *) {
    return submit(task, in->sysMem[0], (*out)->sysMem[0], 4);
}
inline int hbDNNWaitTaskDone(void *, int) { return fake::failure == "wait" ? -1 : 0; }
inline int hbDNNReleaseTask(void *task) { return release_task(task); }
