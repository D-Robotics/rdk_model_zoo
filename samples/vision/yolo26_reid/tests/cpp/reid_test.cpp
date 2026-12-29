// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0

#include "backend.hpp"
#include "reid.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>

static std::atomic<int> active{0};
static int handle;
int hbDNNInitializeFromFiles(void **p, const char **, int) {
  *p = &handle;
  active++;
  return 0;
}
int hbDNNRelease(void *) {
  active--;
  return 0;
}
int hbDNNGetModelNameList(const char ***names, int *n, void *) {
  static const char *m = "reid";
  *names = &m;
  *n = 1;
  return 0;
}
int hbDNNGetModelHandle(void **p, void *model, const char *) {
  *p = model;
  return 0;
}
int hbDNNGetOutputCount(int32_t *n, void *) {
  *n = 1;
  return 0;
}
int hbDNNGetInputCount(int32_t *n, void *) {
#ifdef TEST_DNN_X5
  *n = 1;
#else
  *n = 2;
#endif
  return 0;
}
int hbDNNGetInputTensorProperties(hbDNNTensorProperties *p, void *, int i) {
  *p = {};
#ifdef TEST_DNN_X5
  (void)i;
  p->tensorType = HB_DNN_IMG_TYPE_NV12;
  p->validShape = p->alignedShape = {4, {1, 3, 448, 448}};
  p->alignedByteSize = 448 * 672;
#else
  p->tensorType = HB_DNN_TENSOR_TYPE_U8;
  p->validShape = {4, {1, 448 >> i, 448 >> i, 1 << i}};
  p->stride[0] = p->alignedByteSize = 448 * 448 >> i;
  p->stride[1] = 448;
  p->stride[2] = 1 << i;
  p->stride[3] = 1;
#endif
  return 0;
}
static int output_shape_mode = 0;
int hbDNNGetOutputTensorProperties(hbDNNTensorProperties *p, void *, int) {
  *p = {};
#ifdef TEST_DNN_X5
  p->tensorType = HB_DNN_TENSOR_TYPE_F32;
  if (output_shape_mode == 0)
    p->validShape = p->alignedShape = {2, {1, 512}};
  else if (output_shape_mode == 1)
    p->validShape = p->alignedShape = {4, {1, 512, 1, 1}};
  else
    p->validShape = p->alignedShape = {4, {1, 1, 1, 512}};
  p->alignedByteSize = 2048;
#else
  static thread_local float scales[512];
  std::fill_n(scales, 512, 1.f);
  scales[1] = 2;
  p->quantiType = SCALE;
  p->quantizeAxis = output_shape_mode == 2 ? 3 : 1;
  p->scale = {512, 0, scales, nullptr};
  p->tensorType = HB_DNN_TENSOR_TYPE_S8;
  if (output_shape_mode == 0) {
    p->validShape = {2, {1, 512}};
    p->stride[1] = 2;
    p->stride[0] = p->alignedByteSize = 1024;
  } else if (output_shape_mode == 1) {
    p->validShape = {4, {1, 512, 1, 1}};
    p->stride[1] = 2;
    p->stride[2] = 1;
    p->stride[3] = 1;
    p->stride[0] = p->alignedByteSize = 1024;
  } else {
    p->validShape = {4, {1, 1, 1, 512}};
    p->stride[3] = 2;
    p->stride[2] = 1024;
    p->stride[1] = 1024;
    p->stride[0] = p->alignedByteSize = 1024;
  }
#endif
  return 0;
}
static bool fail_allocation = false;
int test_allocate(TestMemory *m, int n) {
  *m = {calloc(1, n), n};
  active++;
  // The SDK can return storage even when it reports a failed allocation.
  return fail_allocation ? -17 : 0;
}
int test_free(TestMemory *m) {
  free(m->virAddr);
  active--;
  return 0;
}
static bool fail_clean = false;
int test_flush(TestMemory *, int flag) {
  return fail_clean && flag == HB_SYS_MEM_CACHE_CLEAN ? -23 : 0;
}
static bool fail_wait = false;
int test_wait(void *) { return fail_wait ? -1 : 0; }
int test_submit(void *, hbUCPSchedParam *) { return 0; }
int test_release(void *) {
  active--;
  return 0;
}
int test_infer(void **t, hbDNNTensor *out, hbDNNTensor *) {
  *t = &handle;
  active++;
  auto data = YOLO_SYS_MEM(*out)->virAddr;
#ifdef TEST_DNN_X5
  static_cast<float *>(data)[0] = 3;
  static_cast<float *>(data)[1] = 4;
#else
  static_cast<int8_t *>(data)[0] = 3;
  static_cast<int8_t *>(data)[2] = 2;
#endif
  return 0;
}
// Link the production entrypoint under a private name for CLI cases.
int native_main(int argc, char **argv);
int main(int argc, char **argv) {
  if (argc > 1) {
    int status = native_main(argc, argv);
    if (active)
      std::abort();
    return status;
  }
  using Model = yolo::Yolo26ReID;
  yolo::OutputPlan default_plan;
  if (default_plan.type != yolo::OutputPlan::F32)
    std::abort();
  fail_allocation = true;
  try {
    Model model("fake");
    std::abort();
  } catch (const std::runtime_error &error) {
    if (active || std::string(error.what()).find("-17") == std::string::npos)
      std::abort();
  }
  fail_allocation = false;
  Model::RawResult saved;
  {
    Model model("fake");
    cv::Mat source(101, 333, CV_8UC3, cv::Scalar(32, 64, 128));
    auto frame = model.preprocess(source);
    fail_clean = true;
    try {
      model.infer(frame);
      std::abort();
    } catch (const std::runtime_error &error) {
      if (std::string(error.what()).find("-23") == std::string::npos)
        std::abort();
    }
    fail_clean = false;
    saved = model.infer(frame);
    if (model.predict(source) != Model::postprocess(saved))
      std::abort();
    fail_wait = true;
    bool failed = false;
    try {
      model.infer(frame);
    } catch (const std::runtime_error &) {
      failed = true;
    }
    fail_wait = false;
    if (!failed)
      std::abort();
  }
  auto values = yolo::normalized_embedding(saved);
  if (active || values.size() != 512 || values[0] != 0.6 || values[1] != 0.8)
    std::abort();
  for (int i = 0; i < 4; ++i) {
    auto bad = saved;
    if (i == 0) bad.plan.stride++;
    if (i == 1) bad.plan.required_bytes--;
    if (i == 2) bad.output_bytes.resize(2);
    if (i == 3) std::fill(bad.output_bytes.begin(), bad.output_bytes.end(), 0);
    try {
      yolo::normalized_embedding(bad);
      std::abort();
    } catch (const std::invalid_argument &) {}
  }
  for (int mode = 1; mode <= 2; ++mode) {
    output_shape_mode = mode;
    {
      Model model("fake");
      cv::Mat source(101, 333, CV_8UC3, cv::Scalar(32, 64, 128));
      auto result = model.predict(source);
      if (result.size() != 512 || result[0] != 0.6 || result[1] != 0.8)
        std::abort();
    }
    if (active)
      std::abort();
  }
  output_shape_mode = 0;
  {
    yolo::Yolo26ReID::RawResult bad;
    bad.output_bytes.assign(512, uint8_t{1});
    bad.plan.type = yolo::OutputPlan::I8;
    bad.plan.stride = 1;
    bad.plan.required_bytes = 512;
    for (int k = 0; k < 3; ++k) {
      bad.plan.scale.assign(512, 1.0f);
      bad.plan.zero.assign(512, 0.0f);
      if (k == 0)
        bad.plan.scale.pop_back();
      if (k == 1)
        bad.plan.zero.pop_back();
      if (k == 2)
        bad.plan.scale.assign(1, 1.0f);
      try {
        yolo::normalized_embedding(bad);
        std::abort();
      } catch (const std::invalid_argument &) {
      }
    }
    bad.plan.scale.assign(512, 1.0f);
    bad.plan.zero.assign(512, 0.0f);
    auto result = yolo::normalized_embedding(bad);
    if (result.size() != 512 || result[0] <= 0)
      std::abort();
  }
}
