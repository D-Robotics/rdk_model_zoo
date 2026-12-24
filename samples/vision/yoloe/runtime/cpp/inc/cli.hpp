// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "detect.hpp"
#include "../../../../ultralytics_yolo/runtime/cpp/inc/cli.hpp"
#include <string>
#include <vector>
namespace yoloe {
struct CliOptions {
  bool save_result = true;
  SdkModel model;
  Config config;
  std::string model_sha256, image_path, label_path, output;
  int streams = 0;
  std::string source_sha256;
  bool help = false, contours = true;
  std::vector<std::string> argv;
};
/** Populate the shared benchmark contract before allocating any SDK runners. */
inline void configure_benchmark(const CliOptions &cli, const std::string &digest,
                                yolo::BenchmarkOptions &options, yolo::BenchmarkMeta &meta) {
  options.score_threshold = cli.config.score_threshold;
  options.max_det = cli.config.max_det;
  options.nms_threshold = cli.config.protocol == yoloe::Protocol::E11
                              ? cli.config.nms_threshold.value_or(0.7f)
                              : -1.0f;
  options.resize_type = cli.config.resize_type;
  options.json_path = cli.output + "/benchmark.json";
  options.runtime_source_sha256 = cli.source_sha256;
  options.executable_sha256 = digest;
  if (options.executable_sha256.empty())
    throw std::runtime_error("Cannot hash benchmark executable");
  meta.resize_type = options.resize_type;
  meta.output_kind = "instances";
}
struct CliInputs {
  cv::Mat image;
  std::vector<std::string> labels;
  std::string image_sha256, vocabulary_sha256;
};
CliOptions parse_cli(int argc, char **argv);
std::string cli_help();
CliInputs load_cli_inputs(const CliOptions &options);
void create_output_directory(const std::string &path);
void save_cli_outputs(const CliOptions &options, const CliInputs &inputs,
                      const Result &result);
} // namespace yoloe
