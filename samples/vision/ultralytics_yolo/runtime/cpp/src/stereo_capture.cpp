// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include "stereo_decode.hpp"
#include "stereo.hpp"
#include "stereo_inputs.hpp"

#include <opencv2/imgcodecs.hpp>
#include <fstream>
#include <iostream>

namespace {
using Clock = std::chrono::steady_clock;

struct Pipeline {
  yolo::PackedModelOwner packed;
  hbDNNHandle_t model = nullptr;
  std::unique_ptr<yolo::StereoInputs> inputs;
  yolo::TaskOutputs output;
  bool transpose = false;

  const int channels;

  Pipeline(const char *file, bool siamese) : channels(siamese ? 14 : 84) {
    const char **names = nullptr;
    int count = 0;

    if (hbDNNInitializeFromFiles(&packed.handle, &file, 1) ||
        hbDNNGetModelNameList(&names, &count, packed.handle) || count != 1 ||
        !names || !names[0] || hbDNNGetModelHandle(&model, packed.handle, names[0]))
      throw std::runtime_error("Expected a single stereo model");
    inputs.reset(new yolo::StereoInputs(model));
    if (inputs->width() != 1248 || inputs->height() != 384)
      throw std::runtime_error("Expected 1248x384 per view");


    output.bind_stereo(model, [&](const std::vector<yolo::OutputShape> &shapes) {
      const auto &s = shapes.at(0);
      transpose = s.h == 1 && s.w == 9828 && s.c == channels;
      if (!transpose && !(s.h == channels && ((s.w == 9828 && s.c == 1) ||
                                        (s.w == 1 && s.c == 9828))))
        throw std::runtime_error("Unexpected S3D output shape");
    });
    output.allocate();
  }

  std::vector<stereo::Box3D> run(const cv::Mat &left, const cv::Mat &right,
                                 const stereo::Calibration *cal, yolo::StageTiming &time,
                                 const char *raw_file = nullptr) {
    const auto start = Clock::now();
    const auto pair = stereo::canvases(left, right, channels == 14);
    cv::Mat planes[2];
    for (int i = 0; i < 2; ++i)
      cv::cvtColor(pair[i], planes[i], cv::COLOR_BGR2YUV_I420);
    if (!inputs->upload(planes[0].data, planes[1].data, planes[0].total()))
      throw std::runtime_error("Stereo upload failed");
    const auto uploaded = Clock::now();
    if (yolo::infer_tensors_sync(output.tensors(), inputs->tensors(), inputs->count(), model))
      throw std::runtime_error("Stereo inference failed");
    const auto inferred = Clock::now();
    auto raw = output.read();
    cv::Mat data(transpose ? 9828 : channels, transpose ? channels : 9828, CV_32F, raw[0].data());
    cv::Mat canonical;
    if (transpose) cv::transpose(data, canonical);
    else canonical = data;
    if (raw_file) {
      std::ofstream stream;
      stream.exceptions(std::ios::failbit | std::ios::badbit);
      stream.open(raw_file, std::ios::binary);
      stream.write(reinterpret_cast<const char *>(canonical.data), canonical.total() * sizeof(float));
      stream.close();
      return {};
    }
    if (!cal) throw std::invalid_argument("Missing camera parameters");
    auto boxes = stereo::decode(canonical.ptr<float>(), canonical.total(), *cal);
    const auto end = Clock::now();
    using Ms = std::chrono::duration<double, std::milli>;
    time.preprocess_ms = Ms(uploaded - start).count();
    time.runtime_ms = Ms(inferred - uploaded).count();
    time.postprocess_ms = Ms(end - inferred).count();
    time.end_to_end_ms = Ms(end - start).count();
    return boxes;
  }
};
}  // namespace

int main(int argc, char **argv) {
  const bool siamese = argc > 1 && std::string(argv[argc - 1]) == "--siamese";
  if (siamese) --argc;
  if (argc != 5 && argc != 9) {
    std::cerr << "Usage: stereo_capture MODEL LEFT RIGHT OUTPUT.f32 [--siamese]\n"
              << "   or: stereo_capture MODEL LEFT RIGHT CAMERA STREAMS JSON SOURCE_SHA EXE_SHA [--siamese]\n";
    return 2;
  }
  try {
    cv::setNumThreads(cv::getNumberOfCPUs());
    const cv::Mat left = cv::imread(argv[2]), right = cv::imread(argv[3]);
    yolo::StageTiming first;
    if (argc == 5) {
      Pipeline(argv[1], siamese).run(left, right, nullptr, first, argv[4]);
      return 0;
    }
    std::ifstream camera(argv[4]);
    const auto cal = stereo::read_calibration(camera, siamese);
    yolo::BenchmarkOptions options;
    options.enabled = true;
    options.save_result = false;
    options.score_threshold = .001f;
    options.nms_threshold = .7f;
    if (std::string(argv[5]) != "1" && std::string(argv[5]) != "2")
      throw std::invalid_argument("Expected 1 or 2 streams");
    options.pipeline_streams = std::stoi(argv[5]);
    options.json_path = argv[6];
    options.runtime_source_sha256 = argv[7];
    options.executable_sha256 = argv[8];
    yolo::BenchmarkMeta meta;
    meta.model_path = argv[1];
    meta.image_path = std::string(argv[2]) + "," + argv[3];
    meta.implementation = siamese ? "ultralytics_yolo_cpp_siamese" : "ultralytics_yolo_cpp_s3d";
    meta.output_kind = "boxes3d";
    meta.timing_scope = "in_memory_bgr_pair_to_3d_detections";
    meta.online_cpu_threads = cv::getNumberOfCPUs();
    meta.opencv_threads = cv::getNumThreads();
    std::vector<yolo::BenchmarkPipeline> streams;
    for (int i = 0; i < options.pipeline_streams; ++i) {
      auto pipe = std::make_shared<Pipeline>(argv[1], siamese);
      streams.emplace_back([&, pipe](yolo::StageTiming *time, size_t *count, std::string *error) {
        try {
          *count = pipe->run(left, right, &cal, *time).size();
          return true;
        } catch (const std::exception &e) {
          *error = e.what();
          return false;
        }
      });
    }
    size_t count = 0;
    std::string error;
    if (!streams.front()(&first, &count, &error)) throw std::runtime_error(error);
    return yolo::run_benchmark(streams, options, count, meta) ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
