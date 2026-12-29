// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0

#include "backend.hpp"
#include "semseg.hpp"
#include <atomic>
#include <cstdlib>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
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
  static const char *m = "ade";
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
  p->validShape = p->alignedShape = {4, {1, 3, 640, 640}};
  p->alignedByteSize = 640 * 960;
#else
  p->tensorType = HB_DNN_TENSOR_TYPE_U8;
  p->validShape = {4, {1, 640 >> i, 640 >> i, 1 << i}};
  p->stride[0] = p->alignedByteSize = 640 * 640 >> i;
  p->stride[1] = 640;
  p->stride[2] = 1 << i;
  p->stride[3] = 1;
#endif
  return 0;
}
int hbDNNGetOutputTensorProperties(hbDNNTensorProperties *p, void *, int) {
  *p = {};
#ifdef TEST_DNN_X5
  p->tensorType = HB_DNN_TENSOR_TYPE_F32;
  p->validShape = p->alignedShape = {4, {1, 150, 80, 80}};
  p->alignedByteSize = 6400 * 150 * 4;
#else
  static float scales[150] = {1, 3};
  for (int i = 2; i < 150; i++)
    scales[i] = 1;
  p->quantiType = SCALE;
  p->quantizeAxis = 3;
  p->scale = {150, 0, scales, nullptr};
  p->tensorType = HB_DNN_TENSOR_TYPE_S8;
  p->validShape = {4, {1, 80, 80, 150}};
  p->stride[3] = 1;
  p->stride[2] = 160;
  p->stride[1] = 80 * 160;
  p->stride[0] = p->alignedByteSize = 6400 * 160;
#endif
  return 0;
}
static bool fail_allocation = false;
int test_allocate(TestMemory *m, int n) {
  *m = {calloc(1, n), n};
  active++;
  return fail_allocation ? -42 : 0;
}
int test_free(TestMemory *m) {
  free(m->virAddr);
  active--;
  return 0;
}
int test_flush(TestMemory *, int) { return 0; }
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
  for (int i = 0; i < 6400; i++) {
#ifdef TEST_DNN_X5
    static_cast<float *>(data)[6400 + i] = 1;
#else
    auto p = static_cast<int8_t *>(data) + i * 160;
    p[0] = 2;
    p[1] = 1;
#endif
  }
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
  using Model = yolo::Yolo26SemSeg;
  // Even a failed SDK allocation can hand ownership of a buffer to the model.
  fail_allocation = true;
  try {
    Model model("fake");
    std::abort();
  } catch (const std::runtime_error &error) {
    if (active || std::string(error.what()).find("-42") == std::string::npos)
      std::abort();
  }
  fail_allocation = false;

  Model::RawResult saved;
  {
    Model model("fake");
    cv::Mat source(101, 333, CV_8UC3, cv::Scalar(32, 64, 128));
    auto frame = model.preprocess(source);
    if (frame.transform.scale_x != 640. / 333 ||
        frame.transform.scale_y != 195. / 101 || frame.transform.shift_y != 222)
      std::abort();
    saved = model.infer(frame);
    if (saved.transform.shift_y != frame.transform.shift_y ||
        saved.transform.scale_y != frame.transform.scale_y)
      std::abort();
    if (cv::countNonZero(model.predict(source) != Model::postprocess(saved)))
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
  if (active || cv::countNonZero(Model::postprocess(saved) != 1))
    std::abort();
  std::vector<uint8_t> labels;
  for (int c : {-1, 0, 1, 151}) {
    try {
      yolo::semantic_argmax({}, true, c, labels);
      std::abort();
    } catch (const std::invalid_argument &) {
    }
  }
  std::vector<float> logits(6400 * 150);
  cv::Mat reference(640, 640, CV_8U, cv::Scalar(0)), best;
  cv::RNG rng(42);
  for (int i = 0; i < 150; i++) {
    cv::Mat plane(80, 80, CV_32F, logits.data() + 6400 * i), scores;
    rng.fill(plane, cv::RNG::UNIFORM, -1.f, 1.f);
    cv::resize(plane, scores, {640, 640}, 0, 0, cv::INTER_LINEAR);
    if (i == 0)
      best = scores;
    else {
      reference.setTo(i, scores > best);
      cv::max(best, scores, best);
    }
  }
  yolo::semantic_argmax(logits, true, 150, labels);
  if (cv::countNonZero(reference != cv::Mat(640, 640, CV_8U, labels.data())))
    std::abort();

  return active ? 1 : 0;
}
