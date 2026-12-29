// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#pragma once

// Minimal S-series API used by SdkRunner and the shared DNN owners.
// test_sdk.cc supplies the implementations and injects lifecycle failures.
#include <cstdint>

using hbDNNPackedHandle_t = void *;
using hbDNNHandle_t = void *;
using hbUCPTaskHandle_t = void *;

enum { NONE, HB_DNN_TENSOR_TYPE_F32, HB_DNN_TENSOR_TYPE_S8 };
enum { HB_SYS_MEM_CACHE_CLEAN = 1, HB_SYS_MEM_CACHE_INVALIDATE = 2 };
constexpr int HB_UCP_BPU_CORE_ANY = -1;
struct hbUCPSchedParam {
  int backend;
};
#define HB_UCP_INITIALIZE_SCHED_PARAM(param) (*(param) = hbUCPSchedParam{})

struct hbUCPSysMem {
  void *virAddr;
  int memSize;
};
struct hbDNNTensorProperties {
  int tensorType, quantiType, alignedByteSize;
  struct {
    int numDimensions;
    int dimensionSize[3];
  } validShape;
  int stride[3];
};
struct hbDNNTensor {
  hbDNNTensorProperties properties;
  hbUCPSysMem sysMem;
};

int hbDNNInitializeFromFiles(hbDNNPackedHandle_t *, const char **, int);
int hbDNNRelease(hbDNNPackedHandle_t);
int hbDNNGetModelNameList(const char ***, int *, hbDNNPackedHandle_t);
int hbDNNGetModelHandle(hbDNNHandle_t *, hbDNNPackedHandle_t, const char *);
int hbDNNGetInputCount(int32_t *, hbDNNHandle_t);
int hbDNNGetOutputCount(int32_t *, hbDNNHandle_t);
int hbDNNGetInputTensorProperties(hbDNNTensorProperties *, hbDNNHandle_t, int);
int hbDNNGetOutputTensorProperties(hbDNNTensorProperties *, hbDNNHandle_t, int);
int hbUCPMallocCached(hbUCPSysMem *, int, int);
int hbUCPFree(hbUCPSysMem *);
int hbUCPMemFlush(hbUCPSysMem *, int);
int hbDNNInferV2(hbUCPTaskHandle_t *, hbDNNTensor *, hbDNNTensor *, hbDNNHandle_t);
int hbUCPSubmitTask(hbUCPTaskHandle_t, hbUCPSchedParam *);
int hbUCPWaitTaskDone(hbUCPTaskHandle_t, int);
int hbUCPReleaseTask(hbUCPTaskHandle_t);
