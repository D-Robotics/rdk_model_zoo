// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#ifdef DSTEREO_X5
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
static bool v3;
static const bool x5 = std::string(BOARD) == "x5",
                  small = std::string(BOARD) == "s100";
static bool split() { return !x5; }
int hbDNNInitializeFromFiles(hbDNNPackedHandle_t *p, const char **path, int) {
  *p = &live;
  live++;
  v3 = std::string(*path).find("V3.1") != std::string::npos;
  return 0;
}
int hbDNNGetModelNameList(const char ***n, int *c, hbDNNPackedHandle_t) {
  static const char *name = "stereo";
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
  *n = split() ? 4 : 2;
  return 0;
}
int hbDNNGetOutputCount(int *n, hbDNNHandle_t) {
  *n = v3 ? 1 : small ? 4 : 2;
  return 0;
}
int hbDNNGetInputName(const char **n, hbDNNHandle_t, int i) {
  static const char *inputs[] = {
      "infra1",   "infra2",    "img1",   "img2",    "infra1_y", "infra1_uv",
      "infra2_y", "infra2_uv", "img1_y", "img1_uv", "img2_y",   "img2_uv"};
  *n = inputs[i + (split() ? (v3 ? 8 : 4) : (v3 ? 2 : 0))];
  return 0;
}
int hbDNNGetOutputName(const char **n, hbDNNHandle_t, int i) {
  static const char *names[] = {"spx", "disp", "initdisp", "initspx"};
  *n = v3 ? "disp_pred" : failure == 4 && i == 1 ? "other" : names[i];
  return 0;
}
static void layout(hbDNNTensorProperties *p, std::vector<int> dims, int bytes) {
  auto &s = p->validShape;
  s.numDimensions = dims.size();
  for (int j = int(dims.size()) - 1; j >= 0; j--) {
    s.dimensionSize[j] = dims[j];
    p->stride[j] = bytes;
    bytes *= dims[j];
    if (j == int(dims.size()) - 1 && p->tensorType == HB_DNN_TENSOR_TYPE_S16)
      bytes += 16;
  }
  p->alignedByteSize = bytes;
#ifdef DSTEREO_X5
  p->alignedShape = s;
#endif
}
int hbDNNGetInputTensorProperties(hbDNNTensorProperties *p, hbDNNHandle_t,
                                  int i) {
  int w = v3 ? (small ? 504 : 560) : 640;
  int h = x5 ? 352 : v3 ? (small ? 280 : 308) : 416;
#ifdef DSTEREO_X5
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
  if (failure == 5)
    p->stride[0] += 32;
  return 0;
}
int hbDNNGetOutputTensorProperties(hbDNNTensorProperties *p, hbDNNHandle_t,
                                   int i) {
  int w = small && v3 ? 576 : 640;
  int h = x5 ? 352 : v3 ? (small ? 320 : 352) : 416;
  p->tensorType = HB_DNN_TENSOR_TYPE_S16;
  p->quantiType = SCALE;
  static float scales[] = {.5, 1, 1, 1, 1, 1, 1, 1, 1};
  static int zero = 1;
  p->scale = {v3 ? 1 : 9, 1, scales, &zero};
  if (v3)
    layout(p, {1, h, w}, 2);
  else
    layout(p, {1, 9, i ? h / 4 : h, i ? w / 4 : w}, 2);
  if (failure == 3)
    p->stride[0] += 32;
  if (failure == 1)
    p->alignedByteSize = 1;
  if (failure == 6 && i >= 2)
    p->alignedByteSize = 1;
  return 0;
}
static int submit(void **task, hbDNNTensor *out) {
  *task = &live;
  live++;
  for (int i = 0; i < (v3 ? 1 : small ? 4 : 2); i++) {
    auto &p = out[i].properties;
#ifdef DSTEREO_X5
    auto mem = out[i].sysMem[0];
#else
    auto mem = out[i].sysMem;
#endif
    auto dst = static_cast<int16_t *>(mem.virAddr);
    std::fill_n(dst, p.alignedByteSize / 2, 1);
    std::fill_n(dst, p.stride[v3 ? 0 : 1] / 2, v3 || i ? 9 : 3);
  }
  return failure == 2;
}
#ifdef DSTEREO_X5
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
  return 0;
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
int hbDNNInferV2(hbUCPTaskHandle_t *t, hbDNNTensor *out, hbDNNTensor *,
                 hbDNNHandle_t) {
  return submit(t, out);
}
int hbUCPSubmitTask(hbUCPTaskHandle_t, hbUCPSchedParam *) { return 0; }
int hbUCPWaitTaskDone(hbUCPTaskHandle_t, int) { return 0; }
int hbUCPReleaseTask(hbUCPTaskHandle_t) {
  live--;
  return 0;
}
#endif
