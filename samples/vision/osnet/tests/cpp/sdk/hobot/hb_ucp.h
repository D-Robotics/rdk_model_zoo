// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "common.hpp"

constexpr int HB_UCP_BPU_CORE_ANY = 0, HB_UCP_BPU_CORE_0 = 1;
struct hbUCPSchedParam {
    int backend, priority;
};
#define HB_UCP_INITIALIZE_SCHED_PARAM(p) (*(p) = {})
inline int hbUCPMallocCached(Memory *memory, int size, int) { return allocate(memory, size); }
inline int hbUCPFree(Memory *memory) { return release(memory); }
inline int hbUCPMemFlush(Memory *, int) { return 0; }
inline int hbUCPSubmitTask(void *, hbUCPSchedParam *) { return 0; }
inline int hbUCPWaitTaskDone(void *, int) { return fake::failure == "wait" ? -1 : 0; }
inline int hbUCPReleaseTask(void *task) { return release_task(task); }
