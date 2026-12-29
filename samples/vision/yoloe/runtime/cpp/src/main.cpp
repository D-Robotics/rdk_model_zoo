// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include <iostream>
#include "sha256.h"

namespace {
int benchmark(const yoloe::CliOptions &cli, const cv::Mat &image,
              const yoloe::SdkPreflight &gate) {
  using Clock = std::chrono::steady_clock;
  using Ms = std::chrono::duration<double, std::milli>;
  cv::setNumThreads(cv::getNumberOfCPUs());
  yolo::BenchmarkOptions options;
  options.enabled = true;
  options.save_result = false;
  options.pipeline_streams = cli.streams;
  yolo::BenchmarkMeta meta;
  yoloe::configure_benchmark(cli, rdk::sha256_file("/proc/self/exe"), options, meta);
  meta.model_path = cli.model.path;
  meta.image_path = cli.image_path;
  meta.implementation = "yoloe_cpp_pf";
  meta.timing_scope = "in_memory_bgr_to_instances";
  meta.online_cpu_threads = cv::getNumberOfCPUs();
  meta.opencv_threads = cv::getNumThreads();
  // Each stream needs its own SDK buffers. Only the decoded input image is shared.
  std::vector<yolo::BenchmarkPipeline> streams;
  for (int i = 0; i < cli.streams; ++i) {
    auto model = std::make_shared<yoloe::YOLOE>(cli.model, cli.config, gate);
    streams.emplace_back([&image, model](yolo::StageTiming *time, size_t *count,
                                         std::string *error) {
      try {
        // Time the in-memory stages separately, excluding file reads and rendering.
        const auto start = Clock::now();
        const auto input = model->preprocess(image);
        const auto prepared = Clock::now();
        const auto raw = model->infer(input);
        const auto inferred = Clock::now();
        const auto result = model->postprocess(raw);
        const auto end = Clock::now();
        *count = result.size();
        time->preprocess_ms = Ms(prepared - start).count();
        time->runtime_ms = Ms(inferred - prepared).count();
        time->postprocess_ms = Ms(end - inferred).count();
        time->end_to_end_ms = Ms(end - start).count();
        return true;
      } catch (const std::exception &e) {
        *error = e.what();
        return false;
      }
    });
  }
  size_t count = 0;
  std::string error;
  yolo::StageTiming first{};
  if (!streams.front()(&first, &count, &error))
    throw std::runtime_error(error);
  return yolo::run_benchmark(streams, options, count, meta) ? 0 : 1;
}
} // namespace

int main(int argc, char **argv) {
  try {
    auto options = yoloe::parse_cli(argc, argv);
    if (options.help) {
      std::cout << yoloe::cli_help();
      return 0;
    }
    // Check the board and file digests before decoding inputs or creating output.
    auto gate = yoloe::make_preflight(options.model_sha256, options.label_path);
    gate(options.model);
    auto inputs = yoloe::load_cli_inputs(options);
    if (options.save_result) yoloe::create_output_directory(options.output);
    // Benchmark pipelines own one model per stream, so avoid allocating a demo model first.
    if (options.streams)
      return benchmark(options, inputs.image, gate);
    // Normal inference needs one prediction, with optional rendering outside the model.
    yoloe::YOLOE task(options.model, options.config, gate);
    auto result = task.predict(inputs.image);
    if (!options.save_result) {
      std::cout << result.size() << " instances\n";
      return 0;
    }
    yoloe::save_cli_outputs(options, inputs, result);
    std::cout << "Saved " << result.size() << " instances to " << options.output
              << "/report.json\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 2;
  }
}
