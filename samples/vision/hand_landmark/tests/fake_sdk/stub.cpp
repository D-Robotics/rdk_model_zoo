// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#ifdef HAND_X5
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
static int palm, landmark;
static const bool x5 = std::string(BOARD) == "x5";
int hbDNNInitializeFromFiles(hbDNNPackedHandle_t *p, const char **path, int) {
  *p = std::string(*path).find("palm") != std::string::npos ? &palm : &landmark;
  ++live;
  return 0;
}
int hbDNNGetModelNameList(const char ***n, int *c, hbDNNPackedHandle_t) {
  static const char *name = "graph";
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
  *n = x5 ? 1 : 2;
  return 0;
}
int hbDNNGetOutputCount(int *n, hbDNNHandle_t m) {
  *n = m == &palm ? 2 : 3;
  return 0;
}
int hbDNNGetInputName(const char **n, hbDNNHandle_t, int i) {
  *n = x5 ? "image" : i ? "image_y" : "image_uv";
  return 0;
}
int hbDNNGetOutputName(const char **n, hbDNNHandle_t m, int i) {
  static const char *names[] = {"classificators", "regressors", "handedness",
                                "landmarks", "hand_flag"};
  *n = failure == 1 && m == &landmark && i == 2
           ? "bad"
           : names[i + (m == &palm ? 0 : 2)];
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
#ifdef HAND_X5
  p->alignedShape = s;
#endif
}

int hbDNNGetInputTensorProperties(hbDNNTensorProperties *p, hbDNNHandle_t m,
                                  int i) {
  int d = m == &palm ? 192 : 224;
#ifdef HAND_X5
  (void)i;
  p->tensorType = HB_DNN_IMG_TYPE_NV12;
  layout(p, {1, 3, d, d}, 1);
  p->alignedByteSize = d * d * 3 / 2;
#else
  p->tensorType = HB_DNN_TENSOR_TYPE_U8;
  if (i)
    layout(p, {1, d, d, 1}, 1);
  else
    layout(p, {1, d / 2, d / 2, 2}, 1);
  p->stride[0] = p->stride[1] = -1;
  p->alignedByteSize = -1;
#endif
  return 0;
}
int hbDNNGetOutputTensorProperties(hbDNNTensorProperties *p, hbDNNHandle_t m,
                                   int i) {
  p->tensorType = HB_DNN_TENSOR_TYPE_F32;
  std::vector<int> dims = m == &palm ? std::vector<int>{1, 2016, i ? 18 : 1}
                                     : std::vector<int>{1, i == 1 ? 63 : 1};
  if (x5)
    dims.resize(4, 1);
  layout(p, dims, 4);
  if (!x5 && m == &palm && i) {
    p->stride[1] = 128;
    p->alignedByteSize = p->stride[0] = 128 * 2016;
  }
  if (failure == 3)
    p->alignedByteSize = 1;
  if (failure == 4)
    p->stride[1] = 1;
  return 0;
}
static int submit(void **task, hbDNNTensor *out) {
  *task = &live;
  ++live;
  bool detector = out[0].properties.validShape.dimensionSize[1] == 2016;
  for (int i = 0; i < (detector ? 2 : 3); ++i) {
#ifdef HAND_X5
    auto mem = out[i].sysMem[0];
#else
    auto mem = out[i].sysMem;
#endif
    auto *data = static_cast<float *>(mem.virAddr);
    if (detector) {
      if (i == 0) {
        std::fill_n(data, 2016, -10.f);
        data[1] = 5;
      } else {
        std::fill_n(data, out[i].properties.alignedByteSize / 4, 0.f);
        data += out[i].properties.stride[1] / sizeof(float);
        data[0] = 80;
        data[1] = 92;
        data[2] = 40;
        data[3] = 42;
        data[8] = 3;
        data[9] = -4;
      }
    } else if (i == 1) {
      for (int j = 0; j < 63; ++j)
        data[j] = float(j - 2);
    } else
      data[0] = i == 0 ? .25f : .75f;
  }
  return failure == 2 && !detector;
}
#ifdef HAND_X5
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
int hbDNNWaitTaskDone(hbDNNTaskHandle_t, int) { return failure == 5; }
int hbDNNReleaseTask(hbDNNTaskHandle_t) {
  live--;
  return failure == 6;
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
                 hbDNNHandle_t model) {
  int side = model == &palm ? 192 : 224;
  int pitch = side == 224 && std::string(BOARD) == "s600" ? 256 : side;
  for (int i = 0; i < 2; ++i) {
    const auto &p = in[i].properties;
    int height = i ? side : side / 2;
    if (p.stride[1] != pitch || p.stride[0] != pitch * height ||
        p.alignedByteSize != pitch * height)
      return 1;
    auto *data = static_cast<const unsigned char *>(in[i].sysMem.virAddr);
    for (int y = 0; y < height; ++y)
      for (int x = side; x < pitch; ++x)
        if (data[y * pitch + x] != 0)
          return 1;
  }
  return submit(t, out);
}
int hbUCPSubmitTask(hbUCPTaskHandle_t, hbUCPSchedParam *) { return 0; }
int hbUCPWaitTaskDone(hbUCPTaskHandle_t, int) { return failure == 5; }
int hbUCPReleaseTask(hbUCPTaskHandle_t) {
  live--;
  return failure == 6;
}
#endif
