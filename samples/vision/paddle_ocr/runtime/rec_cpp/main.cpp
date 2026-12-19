// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "backend.hpp"
#include "cli.hpp"
#include "rec.hpp"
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
      throw std::runtime_error("Wrong OCR tensor dimensions");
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

struct Pipeline {
  yolo::PackedModelOwner packed;
  hbDNNHandle_t model = nullptr;
  yolo::OutputTensorOwner input, output;
  std::vector<size_t> src, dst;

  const bool orient;
  const int height, width;

  Pipeline(const char* file, int labels)
      : orient(labels == 0), height(orient ? 80 : 48), width(orient ? 160 : 320) {
    const char** names = nullptr;
    int count = 0;
    hbDNNTensorProperties in{}, out{};
    if (hbDNNInitializeFromFiles(&packed.handle, &file, 1) ||
        hbDNNGetModelNameList(&names, &count, packed.handle) || count != 1 ||
        !names || !names[0] || hbDNNGetModelHandle(&model, packed.handle, names[0]) ||
        hbDNNGetInputCount(&count, model) || count != 1 ||
        hbDNNGetOutputCount(&count, model) || count != 1 ||
        hbDNNGetInputTensorProperties(&in, model, 0) ||
        hbDNNGetOutputTensorProperties(&out, model, 0))
      throw std::runtime_error("Expected a standalone recognizer");
    src = layout(in, {1, 3, height, width});
#ifdef YOLO_DNN_STACK_X5
    constexpr bool bayes_e = true;
#else
    constexpr bool bayes_e = false;
#endif
    dst = orient ? layout(out, {1, 2})
                 : layout(out, rec::recognition_shape(labels, out.validShape.numDimensions, bayes_e));
    if (!orient && dst[2] != 1)
      throw std::runtime_error("Expected contiguous CTC class scores");
    if (input.allocate(in) || output.allocate(out)) throw std::runtime_error("Allocation failed");
  }

  std::string run(const cv::Mat& image, const std::vector<std::string>& vocab,
                  yolo::StageTiming& time) {
    const auto start = Clock::now();
    const auto chw = orient ? rec::orientation_input(image) : rec::prepare(image);
    const auto ready = Clock::now();
    auto* data = static_cast<float*>(YOLO_SYS_MEM(input.tensor)->virAddr);
    std::memset(data, 0, input.tensor.properties.alignedByteSize);
    for (int c = 0; c < 3; ++c)
      for (int y = 0; y < height; ++y)
        std::memcpy(data + c * src[1] + y * src[2], chw.data() + (c * height + y) * width,
                    width * sizeof(float));
    if (YOLO_SYS_FLUSH(YOLO_SYS_MEM(input.tensor), HB_SYS_MEM_CACHE_CLEAN) ||
        yolo::infer_tensors_sync(&output.tensor, &input.tensor, 1, model) ||
        YOLO_SYS_FLUSH(YOLO_SYS_MEM(output.tensor), HB_SYS_MEM_CACHE_INVALIDATE))
      throw std::runtime_error("Recognition inference failed");
    const auto done = Clock::now();
    const auto* scores = static_cast<float*>(YOLO_SYS_MEM(output.tensor)->virAddr);
    auto text = orient ? rec::orientation(scores) : rec::decode(scores, dst[1], vocab);
    const auto end = Clock::now();
    time.preprocess_ms = Ms(ready - start).count();
    time.runtime_ms = Ms(done - ready).count();
    time.postprocess_ms = Ms(end - done).count();
    time.end_to_end_ms = Ms(end - start).count();
    return text;
  }
};
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4 && argc != 8)
      throw std::invalid_argument("ppocrv6_rec MODEL CROP DICT|--v5=DICT|--orientation [STREAMS JSON SOURCE_SHA EXE_SHA]");
    cv::setNumThreads(cv::getNumberOfCPUs());
    const auto image = cv::imread(argv[2]);
    const std::string mode(argv[3]);
    const bool orient = mode == "--orientation";
    const bool mobile = mode.rfind("--v5=", 0) == 0;
    std::vector<std::string> vocab;
    if (!orient) {
      std::ifstream file(mobile ? mode.substr(5) : mode);
      if (!file) throw std::invalid_argument("Cannot open dictionary");
      vocab.emplace_back("");
      for (std::string line; std::getline(file, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        vocab.push_back(line);
      }
      vocab.emplace_back(" ");
      if (mobile ? (vocab.size() < 3 || vocab.size() >= rec::classes) : vocab.size() != rec::classes)
        throw std::invalid_argument("Unexpected dictionary");
    }
    auto first = std::make_shared<Pipeline>(argv[1], vocab.size());
    yolo::StageTiming initial;
    const auto reference = first->run(image, vocab, initial);
    std::cout << (orient ? "Degrees: " : "CTC: ") << reference << std::endl;
    if (argc == 4) return 0;
    yolo::BenchmarkOptions options;
    options.enabled = true;
    options.save_result = false;
    if (std::string(argv[4]) != "1" && std::string(argv[4]) != "2")
      throw std::invalid_argument("Expected one or two streams");
    options.pipeline_streams = std::stoi(argv[4]);
    options.json_path = argv[5];
    options.runtime_source_sha256 = argv[6];
    options.executable_sha256 = argv[7];
    yolo::BenchmarkMeta meta;
    meta.model_path = argv[1];
    meta.image_path = argv[2];
    meta.implementation = orient ? "pplcnet_ori_cpp" : mobile ? "ppocrv5_rec_cpp" : "ppocrv6_rec_cpp";
    meta.output_kind = orient ? "degrees" : "ctc_text";
    meta.timing_scope = orient ? "in_memory_bgr_to_degrees" : "in_memory_bgr_to_ctc_text";
    meta.online_cpu_threads = cv::getNumberOfCPUs();
    meta.opencv_threads = cv::getNumThreads();
    std::vector<yolo::BenchmarkPipeline> streams;
    for (int i = 0; i < options.pipeline_streams; ++i) {
      auto pipe = i ? std::make_shared<Pipeline>(argv[1], vocab.size()) : first;
      streams.emplace_back([&, pipe](yolo::StageTiming* time, size_t* count, std::string* error) {
        try {
          if (pipe->run(image, vocab, *time) != reference)
            throw std::runtime_error("Recognition changed across runs");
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
