// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "backend.hpp"
#include "cli.hpp"
#include "retrieval.hpp"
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

  const retrieval::Profile profile;
  const int height, width;

  Pipeline(const char* file, retrieval::Profile config)
      : profile(config), height(config.size), width(config.size) {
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
      throw std::runtime_error("Expected a single image encoder");
    src = layout(in, {1, 3, height, width});
    dst = layout(out, {1, profile.width});
    if (input.allocate(in) || output.allocate(out)) throw std::runtime_error("Allocation failed");
  }

  std::vector<int> run(const cv::Mat& image, const cv::Mat& gallery,
                  yolo::StageTiming& time) {
    const auto start = Clock::now();
    const auto chw = retrieval::prepare(image, profile);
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
      throw std::runtime_error("Image inference failed");
    const auto done = Clock::now();
    const auto* scores = static_cast<float*>(YOLO_SYS_MEM(output.tensor)->virAddr);
    auto indices = retrieval::rank(scores, gallery, profile.width);
    const auto end = Clock::now();
    time.preprocess_ms = Ms(ready - start).count();
    time.runtime_ms = Ms(done - ready).count();
    time.postprocess_ms = Ms(end - done).count();
    time.end_to_end_ms = Ms(end - start).count();
    return indices;
  }
};
}  // namespace

int main(int argc, char** argv) {
  try {
    std::string name = "datacomp_b32";
    if (argc > 2 && std::string(argv[1]) == "--profile") {
      name = argv[2];
      argc -= 2;
      argv += 2;
    }
    const auto profile = retrieval::profile(name);
    if (argc != 4 && argc != 8)
      throw std::invalid_argument("clip_rank [--profile NAME] MODEL IMAGE GALLERY_F32 [STREAMS JSON SOURCE_SHA EXE_SHA]");
    cv::setNumThreads(cv::getNumberOfCPUs());
    const auto image = cv::imread(argv[2]);
    cv::Mat gallery(25014, profile.width, CV_32F);
    std::ifstream file(argv[3], std::ios::binary);
    if (!file.read(reinterpret_cast<char*>(gallery.data), gallery.total() * sizeof(float)) ||
        file.peek() != std::char_traits<char>::eof())
      throw std::invalid_argument("Caption gallery size does not match the selected profile");
    for (int i = 0; i < gallery.rows; ++i) {
      const double norm = cv::norm(gallery.row(i));
      if (!std::isfinite(norm) || std::abs(norm - 1) > 1e-4)
        throw std::invalid_argument("Gallery vectors must have unit norm");
    }
    auto first = std::make_shared<Pipeline>(argv[1], profile);
    yolo::StageTiming initial;
    const auto reference = first->run(image, gallery, initial);
    std::cout << "Caption rows";
    for (int index : reference) std::cout << " " << index;
    std::cout << std::endl;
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
    meta.implementation = name + "_cpp";
    meta.output_kind = "caption_top10";
    meta.timing_scope = "in_memory_bgr_to_top10_of_25014_precomputed_captions";
    meta.online_cpu_threads = cv::getNumberOfCPUs();
    meta.opencv_threads = cv::getNumThreads();
    std::vector<yolo::BenchmarkPipeline> streams;
    for (int i = 0; i < options.pipeline_streams; ++i) {
      auto pipe = i ? std::make_shared<Pipeline>(argv[1], profile) : first;
      streams.emplace_back([&, pipe](yolo::StageTiming* time, size_t* count, std::string* error) {
        try {
          if (pipe->run(image, gallery, *time) != reference)
            throw std::runtime_error("Retrieval changed across runs");
          *count = reference.size();
          return true;
        } catch (const std::exception& e) {
          *error = e.what();
          return false;
        }
      });
    }
    return yolo::run_benchmark(streams, options, reference.size(), meta) ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
