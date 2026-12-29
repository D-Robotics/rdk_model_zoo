// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
//
// Exercise YOLOv5 segmentation with real OpenCV and deterministic SDK doubles.
// These fixtures test stage ownership, decoding and CLI output on the host.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "backend.hpp"
#include "segment.hpp"
#include "cli.hpp"
#include <filesystem>
#include <fstream>

namespace {

std::atomic<int> infer_calls(0);
int fixture_model_count=1;
// Installed by the active scenario; writes the fabricated outputs into the
// freshly allocated SDK tensors of the current inference call.
std::function<void(hbDNNTensor *, int)> fill_outputs;
std::vector<hbDNNTensorProperties> input_metadata;
std::vector<hbDNNTensorProperties> output_metadata;

#define expect(v)                                                              \
  do {                                                                         \
    if (!(v)) throw std::runtime_error(#v);                                    \
  } while (0)

[[maybe_unused]] bool near_value(float value, double expected, double epsilon = 1e-5) {
  return std::fabs(static_cast<double>(value) - expected) < epsilon;
}

[[maybe_unused]] hbDNNTensorProperties packed_input(int h, int w) {
  hbDNNTensorProperties p{};
  p.tensorType = HB_DNN_IMG_TYPE_NV12;
  p.quantiType = NONE;
  p.tensorLayout = HB_DNN_LAYOUT_NCHW;
  p.validShape = {4, {1, 3, h, w}};
  p.alignedShape = p.validShape;
  p.alignedByteSize = h * w * 3 / 2;
  return p;
}

[[maybe_unused]] hbDNNTensorProperties byte_plane(int tensor_type, int rows, int cols,
                                 int channels) {
  hbDNNTensorProperties p{};
  p.tensorType = tensor_type;
  p.quantiType = NONE;
  p.tensorLayout = HB_DNN_LAYOUT_NHWC;
  p.validShape = {4, {1, rows, cols, channels}};
  p.alignedShape = p.validShape;
  p.stride[3] = 1;
  p.stride[2] = channels;
  p.stride[1] = cols * channels;
  p.stride[0] = rows * cols * channels;
  p.alignedByteSize = p.stride[0];
  return p;
}

hbDNNTensorProperties float_map(int h, int w, int c) {
  hbDNNTensorProperties p{};
  p.tensorType = HB_DNN_TENSOR_TYPE_F32;
  p.quantiType = NONE;
  p.tensorLayout = HB_DNN_LAYOUT_NHWC;
  p.validShape = {4, {1, h, w, c}};
  p.alignedShape = p.validShape;
  p.stride[3] = 4;
  p.stride[2] = c * 4;
  p.stride[1] = w * c * 4;
  p.stride[0] = h * w * c * 4;
  p.alignedByteSize = p.stride[0];
  return p;
}

void install_input(int h, int w) {
#ifdef YOLO_DNN_STACK_X5
  input_metadata = {packed_input(h, w)};
#else
  input_metadata = {byte_plane(HB_DNN_TENSOR_TYPE_U8, h, w, 1),
                    byte_plane(HB_DNN_TENSOR_TYPE_U8, h / 2, w / 2, 2)};
#endif
}

float *tensor_data(hbDNNTensor *tensor) {
  return static_cast<float *>(YOLO_SYS_MEM(*tensor)->virAddr);
}

void fill_negative(hbDNNTensor *outputs, int count) {
  for (int i = 0; i < count; ++i) {
    float *data = tensor_data(outputs + i);
    const int values = outputs[i].properties.alignedByteSize / 4;
    for (int j = 0; j < values; ++j) data[j] = -100.0f;
  }
}

int output_index(hbDNNTensor *outputs, int count, int h, int w, int c) {
  for (int i = 0; i < count; ++i) {
    const hbDNNTensorShape &shape = outputs[i].properties.validShape;
    if (shape.dimensionSize[1] == h && shape.dimensionSize[2] == w &&
        shape.dimensionSize[3] == c)
      return i;
  }
  throw std::runtime_error("fixture output role not found");
}

std::vector<uint8_t> constant_bgr(int rows, int cols) {
  const cv::Mat image(rows, cols, CV_8UC3, cv::Scalar(60, 120, 200));
  const uint8_t *begin = image.ptr<uint8_t>();
  return std::vector<uint8_t>(begin, begin + static_cast<size_t>(rows) * cols * 3);
}

}  // namespace

// SDK hooks at global scope: the production sources reference these symbols
// from other translation units.
int hbDNNInitializeFromFiles(void **handle, const char **, int) {
  *handle = reinterpret_cast<void *>(1);
  return 0;
}
int hbDNNGetModelNameList(const char ***names, int *count, void *) {
  static const char *model_name = "fixture_model";
  *names = &model_name;
  *count = fixture_model_count;
  return 0;
}
int hbDNNGetModelHandle(void **out, void *model, const char *) {
  *out = model;
  return 0;
}
int hbDNNGetInputCount(int32_t *n, hbDNNHandle_t) {
  *n = static_cast<int32_t>(input_metadata.size());
  return 0;
}
int hbDNNGetInputTensorProperties(hbDNNTensorProperties *p, hbDNNHandle_t,
                                  int i) {
  if (i < 0 || i >= static_cast<int>(input_metadata.size())) return -1;
  *p = input_metadata[i];
  return 0;
}
int hbDNNGetOutputCount(int32_t *n, hbDNNHandle_t) {
  *n = static_cast<int32_t>(output_metadata.size());
  return 0;
}
int hbDNNGetOutputTensorProperties(hbDNNTensorProperties *p, hbDNNHandle_t,
                                   int i) {
  if (i < 0 || i >= static_cast<int>(output_metadata.size())) return -1;
  *p = output_metadata[i];
  return 0;
}
int test_allocate(TestMemory *m, int n) {
  if (n <= 0) return -1;
  m->virAddr = std::calloc(static_cast<size_t>(n), 1);
  m->memSize = n;
  return m->virAddr == nullptr ? -1 : 0;
}
int test_free(TestMemory *m) {
  std::free(m->virAddr);
  m->virAddr = nullptr;
  return 0;
}
int test_flush(TestMemory *, int) { return 0; }
int test_infer(void **task, hbDNNTensor *outputs, hbDNNTensor *inputs) {
  (void)inputs;
  if (!fill_outputs) return -1;
  *task = reinterpret_cast<void *>(1);
  ++infer_calls;
  fill_outputs(outputs, static_cast<int>(output_metadata.size()));
  return 0;
}
int test_wait(void *) { return 0; }
int test_release(void *) { return 0; }
int test_submit(void *, hbUCPSchedParam *) { return 0; }
int hbDNNRelease(void *) { return 0; }


int main() {
  install_input(640,640);
  output_metadata = {float_map(160,160,32), float_map(20,20,351),
                     float_map(80,80,351), float_map(40,40,351)};
  fill_outputs = [](hbDNNTensor* outputs, int count) {
    fill_negative(outputs,count);
    float* head = tensor_data(outputs + output_index(outputs,count,80,80,351));
    float* p = head+(40*80+40)*351;
    std::fill(p,p+117,0.F);
    p[4]=8; p[8]=8; p[85]=1;
    float* proto = tensor_data(outputs + output_index(outputs,count,160,160,32));
    std::fill(proto,proto+160*160*32,1.F);
  };
  yolov5::YoloV5Segment model({YOLOV5_TARGET_NAME,"fixture"});
  yolov5::Yolov5::Input input{constant_bgr(320,640),640,320};
  auto prepared=model.preprocess(input);
  expect(prepared.geometry.top==160 && prepared.geometry.width==640);
  auto raw=model.infer(prepared);
  auto result=model.postprocess(raw);
  expect(result.size()==1 && result[0].box.class_id==3);
  expect(size_t(cv::countNonZero(result[0].mask))==result[0].mask.total());
  auto again=model.predict(input);
  expect(again.size()==1 && raw.outputs[0][(40*80+40)*351+4]==8);
  for(auto& head:raw.outputs) std::fill(head.begin(),head.end(),-100.F);
  expect(model.postprocess(raw).empty());
  // Sigmoid(log(4)) = 0.8. For the 23-pixel anchor, computing the
  // square in double moves the top edge by several float steps before NMS.
  raw.geometry={0,0,640,640,640,640};
  auto* anchor=raw.outputs[0].data()+(4*80+40)*351+2*117;
  std::fill(anchor,anchor+117,0.F);
  anchor[3]=std::log(4.F);
  anchor[4]=anchor[8]=8.F;
  auto rounded=model.postprocess(raw);
  const float scale=1.6F;
  const float half_height=(scale*scale)*23.F/2.F;
  expect(rounded.size()==1 && rounded[0].box.y1==36.F-half_height);
  // 323 * 640 / 643 rounds to 321, leaving 159 rows above and 160 below.
  const auto odd = model.preprocess({constant_bgr(323,643),643,323});
  expect(odd.geometry.width == 640 && odd.geometry.height == 321);
  expect(odd.geometry.left == 0 && odd.geometry.top == 159);
  cv::Mat gray;
  cv::cvtColor(cv::Mat(2,2,CV_8UC3,cv::Scalar::all(114)), gray, cv::COLOR_BGR2YUV_I420);
  for (int row : {0, 158, 480, 639}) {
    expect(odd.y[row*640] == gray.data[0]);
    expect(odd.uv[(row/2)*640] == 128 && odd.uv[(row/2)*640+1] == 128);
  }
  expect(odd.y[159*640] != gray.data[0] && odd.y[479*640] != gray.data[0]);

  auto& head = raw.outputs[0];
  std::fill(head.begin(), head.end(), -100.F);
  auto candidate = [&](int x, int y, int a, int cls, float score) {
    float* p = head.data() + (y*80+x)*351 + a*117;
    std::fill(p, p+117, 0.F);
    p[4] = score;
    p[5+cls] = 8.F;
    return p;
  };
  // Nine large boxes centered one stride apart overlap the best box.
  for (int y = 39; y <= 41; ++y) {
    for (int x = 39; x <= 41; ++x) {
      auto* p = candidate(x, y, 0, 3, x == 40 && y == 40 ? 8.F : 4.F);
      p[2] = p[3] = 5.F;
    }
  }
  auto dense = model.postprocess(raw);
  expect(dense.size() == 1 && dense[0].box.class_id == 3);
  expect(near_value((dense[0].box.x1 + dense[0].box.x2)/2, 324));
  auto* other = candidate(40, 40, 1, 7, 6.F);
  other[2] = 1.3F;
  other[3] = .6F;
  auto mixed = model.postprocess(raw);
  expect(mixed.size() == 2 && mixed[0].box.class_id == 3 && mixed[1].box.class_id == 7);

  // 320 disjoint boxes with strictly decreasing scores in row-major order.
  std::fill(head.begin(), head.end(), -100.F);
  for (int i = 0; i < 320; ++i)
    candidate(2 + 3*(i%20), 2 + 3*(i/20), 0, 3, 5.F - i*.01F);
  const auto limited = model.postprocess(raw);
  expect(limited.size() == 100 && limited.back().box.y1 == 14*8+4-6.5F);
  yolov5::YoloV5Segment extended({YOLOV5_TARGET_NAME,"fixture",.25F,.45F,300});
  const auto expanded = extended.postprocess(raw);
  expect(expanded.size() == 300 && expanded.back().box.y1 == 44*8+4-6.5F);

  const auto folder = std::filesystem::temp_directory_path() /
                      (std::string("v5-segment-test-") + YOLOV5_TARGET_NAME);
  std::filesystem::create_directories(folder);
  yolov5::RuntimeOptions options;
  options.target=YOLOV5_TARGET_NAME;
  options.model_path="fixture";
  options.task="segment";
  options.image_path=(folder/"input.png").string();
  options.output_path=(folder/"result.png").string();
  options.dump_dir=(folder/"dump").string();
  options.json_path=(folder/"benchmark.json").string();
  options.opencv_threads=1;
  options.warmup=0;
  options.runs=1;
  options.rounds=1;
  expect(cv::imwrite(options.image_path, cv::Mat(320,640,CV_8UC3,cv::Scalar::all(60))));
  yolov5::SourceImage source(options);
  expect(yolov5::report_segment(options,again,source)==0);
  expect(std::filesystem::exists(options.output_path));
  expect(std::filesystem::exists(std::filesystem::path(options.dump_dir)/"instances.json"));
  expect(cv::countNonZero(cv::imread(options.dump_dir+"/mask_0.png",0))>0);
  std::filesystem::remove(options.output_path);
  options.save_result=false;
  expect(yolov5::report_segment(options,again,source)==0);
  expect(!std::filesystem::exists(options.output_path));
  expect(yolov5::benchmark_segment(options,input,model,again.size())==0);
  options.pipeline_streams=2;
  expect(yolov5::benchmark_segment(options,input,model,again.size())==0);
  std::ifstream json(options.json_path);
  const std::string report((std::istreambuf_iterator<char>(json)), {});
  expect(report.find("yolov5_v7_segment_cpp")!=std::string::npos);
  expect(report.find("\"pipeline_streams\": 2")!=std::string::npos);
  expect(report.find("\"max_det\": 100")!=std::string::npos);
  std::filesystem::remove_all(folder);
  fixture_model_count=2;
  bool model_count_rejected=false;
  try { yolov5::YoloV5Segment invalid({YOLOV5_TARGET_NAME,"fixture"}); }
  catch (const std::exception&) { model_count_rejected=true; }
  expect(model_count_rejected);
  fixture_model_count=1;
  output_metadata[0].tensorType=HB_DNN_TENSOR_TYPE_S16;
  bool rejected=false;
  try { yolov5::YoloV5Segment invalid({YOLOV5_TARGET_NAME,"fixture"}); }
  catch (const std::exception&) { rejected=true; }
  expect(rejected);
}
