// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "backend.hpp"
#include "cli.hpp"
#include "prompts.hpp"
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iostream>
#include <memory>

namespace {
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;

std::vector<size_t> layout(const hbDNNTensorProperties& p, const std::vector<int>& expected) {
  int rank = p.validShape.numDimensions;
  if (rank != static_cast<int>(expected.size()) || p.tensorType != HB_DNN_TENSOR_TYPE_F32 ||
      p.quantiType != NONE || p.alignedByteSize <= 0)
    throw std::runtime_error("Expected static unquantized FP32 feature map");
  size_t span = sizeof(float);
  std::vector<size_t> stride(rank);
  for (int i = rank - 1; i >= 0; --i) {
    if (p.validShape.dimensionSize[i] != expected[i])
      throw std::runtime_error("Wrong encoder tensor dimensions");
#ifdef YOLO_DNN_STACK_X5
    if (p.alignedShape.numDimensions != rank || p.alignedShape.dimensionSize[i] < expected[i])
      throw std::runtime_error("Invalid X5 alignment");
    stride[i] = span;
    span *= p.alignedShape.dimensionSize[i];
#else
    if (p.stride[i] <= 0 || static_cast<size_t>(p.stride[i]) < span || p.stride[i] % sizeof(float))
      throw std::runtime_error("Invalid UCP stride");
    stride[i] = p.stride[i];
    span += stride[i] * (expected[i] - 1);
#endif
    if (span > static_cast<size_t>(p.alignedByteSize))
      throw std::runtime_error("Tensor exceeds physical allocation");
    stride[i] /= sizeof(float);
  }
  if (stride.back() != 1) throw std::runtime_error("Expected contiguous innermost axis");
  return stride;
}

using Shape = std::vector<int64_t>;
const std::array<Shape, 3> shapes = {{{1, 256, 64, 64}, {1, 32, 256, 256}, {1, 64, 128, 128}}};
const char* const features[] = {"embedding", "high_4", "high_8"};

void expect(const Ort::Value& tensor, const Shape& shape) {
  const auto info = tensor.GetTensorTypeAndShapeInfo();
  if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || info.GetShape() != shape)
    throw std::runtime_error("Wrong FP32 graph output");
}

Ort::Value as_tensor(float* data, const Shape& shape) {
  auto cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  size_t count = 1;
  for (auto axis : shape) count *= axis;
  return Ort::Value::CreateTensor<float>(cpu, data, count, shape.data(), shape.size());
}

class Encoder {
  yolo::PackedModelOwner packed_;
  hbDNNHandle_t model_ = nullptr;
  yolo::OutputTensorOwner input_, owners_[3];
  hbDNNTensor outputs_[3]{};
  std::vector<size_t> src_, strides_[3];
  std::vector<float> buffers_[3];
  int channels_[3] = {-1, -1, -1};
  int count_ = 0;

 public:
  Encoder(const char* file, int count) : count_(count) {
    const char** names = nullptr;
    int n = 0;
    hbDNNTensorProperties in{};
    if (hbDNNInitializeFromFiles(&packed_.handle, &file, 1) ||
        hbDNNGetModelNameList(&names, &n, packed_.handle) || n != 1 || !names || !names[0] ||
        hbDNNGetModelHandle(&model_, packed_.handle, names[0]) ||
        hbDNNGetInputCount(&n, model_) || n != 1 ||
        hbDNNGetOutputCount(&n, model_) || n != count_ ||
        hbDNNGetInputTensorProperties(&in, model_, 0))
      throw std::runtime_error("Unexpected encoder model or feature count");
    src_ = layout(in, {1, 3, 1024, 1024});
    if (input_.allocate(in)) throw std::runtime_error("Input allocation failed");
    for (int i = 0; i < n; ++i) {
      hbDNNTensorProperties p{};
      if (hbDNNGetOutputTensorProperties(&p, model_, i) || p.validShape.numDimensions != 4)
        throw std::runtime_error("Missing encoder output shape");
      int k = 0;
      while (k < n && p.validShape.dimensionSize[1] != shapes[k][1]) ++k;
      if (k == n || channels_[k] != -1) throw std::runtime_error("Ambiguous feature map");
      channels_[k] = i;
      const auto& s = shapes[k];
      strides_[k] = layout(p, std::vector<int>(s.begin(), s.end()));
      buffers_[k].resize(s[1] * s[2] * s[3]);
      if (owners_[i].allocate(p)) throw std::runtime_error("Output allocation failed");
      outputs_[i] = owners_[i].tensor;
    }
  }

  std::vector<Ort::Value> run(const float* chw) {
    auto* dst = static_cast<float*>(YOLO_SYS_MEM(input_.tensor)->virAddr);
    std::memset(dst, 0, input_.tensor.properties.alignedByteSize);
    for (int c = 0; c < 3; ++c)
      for (int y = 0; y < 1024; ++y)
        std::copy_n(chw + (c * 1024 + y) * 1024, 1024, dst + c * src_[1] + y * src_[2]);
    if (YOLO_SYS_FLUSH(YOLO_SYS_MEM(input_.tensor), HB_SYS_MEM_CACHE_CLEAN) ||
        yolo::infer_tensors_sync(outputs_, &input_.tensor, 1, model_))
      throw std::runtime_error("Encoder inference failed");
    std::vector<Ort::Value> values;
    for (int k = 0; k < count_; ++k) {
      auto& out = outputs_[channels_[k]];
      if (YOLO_SYS_FLUSH(YOLO_SYS_MEM(out), HB_SYS_MEM_CACHE_INVALIDATE))
        throw std::runtime_error("Feature cache invalidation failed");
      const auto* src = static_cast<const float*>(YOLO_SYS_MEM(out)->virAddr);
      const auto& shape = shapes[k];
      auto* data = buffers_[k].data();
      for (int c = 0; c < shape[1]; ++c)
        for (int y = 0; y < shape[2]; ++y)
          std::copy_n(src + c * strides_[k][1] + y * strides_[k][2],
                      shape[3], data + (c * shape[2] + y) * shape[3]);
      values.push_back(as_tensor(data, shape));
    }
    return values;
  }
};

struct Pipeline {
  Ort::Session decoder{nullptr}, cpu{nullptr};
  std::unique_ptr<Encoder> board;
  int count;

  Pipeline(Ort::Env& env, const char* model, const char* path, bool reference) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    decoder = Ort::Session(env, path, options);
    const auto inputs = decoder.GetInputCount();
    if ((inputs != 2 && inputs != 4) || decoder.GetOutputCount() != 2)
      throw std::runtime_error("Expected a single-box decoder");
    count = static_cast<int>(inputs - 1);
    if (reference) cpu = Ort::Session(env, model, options);
    else board = std::make_unique<Encoder>(model, count);
  }

  sam::Mask run(const cv::Mat& image, sam::Box box, yolo::StageTiming& time) {
    const auto start = Clock::now();
    auto xyxy = sam::prompt(box, image.size());
    auto chw = sam::prepare(image);
    const auto ready = Clock::now();
    std::vector<Ort::Value> maps;
    if (board) {
      maps = board->run(chw.data());
    } else {
      const char* name = "image";
      auto input = as_tensor(chw.data(), {1, 3, 1024, 1024});
      maps = cpu.Run(Ort::RunOptions{nullptr}, &name, &input, 1, features, count);
    }
    for (int i = 0; i < count; ++i) expect(maps[i], shapes[i]);
    maps.insert(maps.begin(), as_tensor(xyxy.data(), {1, 4}));
    const char* names[] = {"box", features[0], features[1], features[2]};
    const char* outputs[] = {"masks", "scores"};
    auto result = decoder.Run(Ort::RunOptions{nullptr}, names, maps.data(), maps.size(), outputs, 2);
    const auto done = Clock::now();
    expect(result[0], {1, 4, 256, 256});
    expect(result[1], {1, 4});
    auto mask = sam::restore(result[0].GetTensorData<float>(), result[1].GetTensorData<float>(),
                             image.size(), count == 3);
    const auto end = Clock::now();
    time.preprocess_ms = Ms(ready - start).count();
    time.runtime_ms = Ms(done - ready).count();
    time.postprocess_ms = Ms(end - done).count();
    time.end_to_end_ms = Ms(end - start).count();
    return mask;
  }
};
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 9 && argc != 13)
      throw std::invalid_argument("sam_box ENCODER DECODER IMAGE X1 Y1 X2 Y2 MASK.png [1|2 JSON SOURCE_SHA EXE_SHA]");
    const std::string model = argv[1];
    const bool reference = model.size() >= 5 && model.substr(model.size() - 5) == ".onnx";
    if (reference && argc == 13) throw std::invalid_argument("Benchmarks require a compiled encoder");
    auto image = cv::imread(argv[3], cv::IMREAD_COLOR);
    sam::Box box;
    for (int i = 0; i < 4; ++i) {
      size_t end = 0;
      const std::string value = argv[4 + i];
      box[i] = std::stof(value, &end);
      if (end != value.size()) throw std::invalid_argument("Invalid coordinate");
    }
    sam::prompt(box, image.size());
    const std::string output = argv[8];
    if (output.size() < 5 || output.substr(output.size() - 4) != ".png" || std::ifstream(output))
      throw std::invalid_argument("Supply a new PNG path");
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "sam_box");
    auto first = std::make_shared<Pipeline>(env, argv[1], argv[2], reference);
    yolo::StageTiming timing{};
    auto mask = first->run(image, box, timing);
    if (!cv::imwrite(output, mask.pixels)) throw std::runtime_error("Mask write failed");
    std::cout << "token=" << mask.index << " quality=" << mask.quality
              << " foreground=" << cv::countNonZero(mask.pixels) << std::endl;
    if (argc == 9) return 0;
    if (std::string(argv[9]) != "1" && std::string(argv[9]) != "2")
      throw std::invalid_argument("Expected one or two streams");
    yolo::BenchmarkOptions options;
    options.enabled = true;
    options.save_result = false;
    options.pipeline_streams = std::stoi(argv[9]);
    options.json_path = argv[10];
    options.runtime_source_sha256 = argv[11];
    options.executable_sha256 = argv[12];
    yolo::BenchmarkMeta meta;
    meta.model_path = model;
    meta.image_path = argv[3];
    meta.implementation = "sam_box_cpp";
    meta.output_kind = "binary_mask";
    meta.timing_scope = "in_memory_bgr_and_box_to_original_size_mask_including_cpu_decoder";
    meta.online_cpu_threads = cv::getNumberOfCPUs();
    meta.opencv_threads = cv::getNumThreads();
    std::vector<yolo::BenchmarkPipeline> streams;
    for (int i = 0; i < options.pipeline_streams; ++i) {
      auto pipe = i ? std::make_shared<Pipeline>(env, argv[1], argv[2], false) : first;
      streams.emplace_back([&, pipe](yolo::StageTiming* time, size_t* count, std::string* error) {
        try {
          auto current = pipe->run(image, box, *time);
          if (current.index != mask.index || cv::countNonZero(current.pixels != mask.pixels))
            throw std::runtime_error("Mask changed across runs");
          *count = 1;
          return true;
        } catch (const std::exception& e) {
          *error = e.what();
          return false;
        }
      });
    }
    return yolo::run_benchmark(streams, options, 1, meta) ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
