// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "hobot/hb_ucp.h"
#include "hobot/hb_ucp_sys.h"
#include <cstdint>

using hbDNNPackedHandle_t = void *;
using hbDNNHandle_t = void *;
enum { HB_DNN_TENSOR_TYPE_F32, HB_DNN_TENSOR_TYPE_S32, HB_DNN_TENSOR_TYPE_S8 };
constexpr int NONE = 0;

// Paraformer uses fixed tensors with up to three axes and byte strides.
struct hbDNNTensorProperties {
  struct {
    int numDimensions;
    int dimensionSize[3];
  } validShape;
  int stride[3];
  int tensorType, quantiType, alignedByteSize;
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
int hbDNNGetInputName(const char **, hbDNNHandle_t, int);
int hbDNNGetOutputName(const char **, hbDNNHandle_t, int);
int hbDNNGetInputTensorProperties(hbDNNTensorProperties *, hbDNNHandle_t, int);
int hbDNNGetOutputTensorProperties(hbDNNTensorProperties *, hbDNNHandle_t, int);
int hbDNNInferV2(hbUCPTaskHandle_t *, hbDNNTensor *, hbDNNTensor *, hbDNNHandle_t);
