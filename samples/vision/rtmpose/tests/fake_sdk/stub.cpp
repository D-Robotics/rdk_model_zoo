// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#ifdef RTMPOSE_X5
#include "dnn/hb_dnn.h"
using hbDNNPackedHandle_t = hbPackedDNNHandle_t;
#else
#include "hobot/dnn/hb_dnn.h"
#endif
#include "platform_identity.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
namespace rdk {
NativeIdentity read_native_identity() { return {BOARD, "", "", ""}; }
} // namespace rdk
int live = 0, failure = 0;
static const bool x5 = std::string(BOARD) == "x5";
static int k, w;
static bool split() { return !x5; }
int hbDNNInitializeFromFiles(hbDNNPackedHandle_t *p, const char **path, int) {
  *p = &live;
  live++;
  std::string model(*path);
  k = model.find("hand-21") != std::string::npos     ? 21
      : model.find("wholebody") != std::string::npos ? 133
                                                     : 17;
  w = k == 21 ? 256 : 192;
  return 0;
}
int hbDNNGetModelNameList(const char ***n, int *c, hbDNNPackedHandle_t) {
  static const char *name = "pose";
  *n = &name;
  *c = 1;
  return 0;
}
int hbDNNGetModelHandle(hbDNNHandle_t *p, hbDNNPackedHandle_t m, const char *) {
  *p = m;
  return 0;
}
int hbDNNRelease(hbDNNPackedHandle_t) {
  live--;
  return 0;
}
int hbDNNGetInputCount(int *n, hbDNNHandle_t) {
  *n = split() ? 2 : 1;
  return 0;
}
int hbDNNGetOutputCount(int *n, hbDNNHandle_t) {
  *n = 2;
  return 0;
}
int hbDNNGetInputName(const char **n, hbDNNHandle_t, int i) {
  *n = split() ? (i ? "image_uv" : "image_y") : "image";
  return 0;
}
int hbDNNGetOutputName(const char **n, hbDNNHandle_t, int i) {
  *n = i ? (failure == 4 ? "other" : "simcc_x") : "simcc_y";
  return 0;
}
static void layout(hbDNNTensorProperties *p, std::vector<int> dims, int bytes) {
  auto &s = p->validShape;
  s.numDimensions = dims.size();
  for (int j = int(dims.size()) - 1; j >= 0; j--) {
    s.dimensionSize[j] = dims[j];
    p->stride[j] = bytes;
    bytes *= dims[j];
    if (j == 2 && p->tensorType == HB_DNN_TENSOR_TYPE_S16)
      bytes += 16;
  }
  p->alignedByteSize = bytes;
#ifdef RTMPOSE_X5
  p->alignedShape = s;
#endif
}
int hbDNNGetInputTensorProperties(hbDNNTensorProperties *p, hbDNNHandle_t,
                                  int i) {
  int h = 256;
#ifdef RTMPOSE_X5
  p->tensorType = HB_DNN_IMG_TYPE_NV12;
#else
  p->tensorType = HB_DNN_TENSOR_TYPE_U8;
#endif
  if (!split())
    layout(p, {1, 3, h, w}, 1);
  else if (i % 2)
    layout(p, {1, h / 2, w / 2, 2}, 1);
  else
    layout(p, {1, h, w, 1}, 1);
  if (split() && failure != 5) {
    p->stride[0] = p->stride[1] = -1;
    p->alignedByteSize = -1;
  }
  if (failure == 5)
    p->stride[0] += 32;
  return 0;
}
int hbDNNGetOutputTensorProperties(hbDNNTensorProperties *p, hbDNNHandle_t,
                                   int i) {
  p->tensorType = HB_DNN_TENSOR_TYPE_S16;
  p->quantiType = SCALE;
  static float scale = .5;
  static int zero = 1;
  p->scale = {1, 1, &scale, &zero};
  int bins = i ? 2 * w : 512;
  layout(p, x5 ? std::vector<int>{1, k, bins, 1} : std::vector<int>{1, k, bins},
         2);
  if (failure == 3)
    p->stride[0] += 32;
  if (failure == 1)
    p->alignedByteSize = 1;
  if (failure == 6)
    p->scale.scaleLen = 0;
  return 0;
}
static int submit(void **task, hbDNNTensor *out) {
  *task = &live;
  live++;
  for (int i = 0; i < 2; i++) {
    auto &p = out[i].properties;
#ifdef RTMPOSE_X5
    auto mem = out[i].sysMem[0];
#else
    auto mem = out[i].sysMem;
#endif
    auto dst = static_cast<int16_t *>(mem.virAddr);
    std::fill_n(dst, p.alignedByteSize / 2, 1);
    for (int j = 0; j < k; j++)
      dst[j * p.stride[1] / 2 + (i ? w : 256) + j] = i ? 9 : 3;
  }
  return failure == 2;
}
#ifdef RTMPOSE_X5
int hbSysAllocCachedMem(hbSysMem *m, int n) {
  live++;
  m->virAddr = malloc(n);
  return 0;
}
int hbSysFreeMem(hbSysMem *m) {
  live--;
  free(m->virAddr);
  return 0;
}
int hbSysFlushMem(hbSysMem *, int) { return 0; }
int hbDNNInfer(hbDNNTaskHandle_t *t, hbDNNTensor **out, hbDNNTensor *,
               hbDNNHandle_t, hbDNNInferCtrlParam *) {
  return submit(t, *out);
}
int hbDNNWaitTaskDone(hbDNNTaskHandle_t, int) { return 0; }
int hbDNNReleaseTask(hbDNNTaskHandle_t) {
  live--;
  return failure == 7;
}
#else
int hbUCPMallocCached(hbUCPSysMem *m, int n, int) {
  live++;
  m->virAddr = malloc(n);
  return 0;
}
int hbUCPFree(hbUCPSysMem *m) {
  live--;
  free(m->virAddr);
  return 0;
}
int hbUCPMemFlush(hbUCPSysMem *, int) { return 0; }
int hbDNNInferV2(hbUCPTaskHandle_t *t, hbDNNTensor *out, hbDNNTensor *in,
                 hbDNNHandle_t) {
  if (in[0].properties.stride[1] != w ||
      in[1].properties.alignedByteSize != 128 * w)
    return -1;
  return submit(t, out);
}
int hbUCPSubmitTask(hbUCPTaskHandle_t, hbUCPSchedParam *) { return 0; }
int hbUCPWaitTaskDone(hbUCPTaskHandle_t, int) { return 0; }
int hbUCPReleaseTask(hbUCPTaskHandle_t) {
  live--;
  return failure == 7;
}
#endif
