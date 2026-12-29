// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "detect.hpp"
#include <string>
#include <vector>
namespace yoloe {
/// Parsed launch settings. A nonzero streams count selects benchmark mode.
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
/// Decoded BGR image, ordered vocabulary and digests of the original files.
struct CliInputs {
  cv::Mat image;
  std::vector<std::string> labels;
  std::string image_sha256, vocabulary_sha256;
};
CliOptions parse_cli(int argc, char **argv);
std::string cli_help();
CliInputs load_cli_inputs(const CliOptions &options);
void create_output_directory(const std::string &path);
/// Run one model per stream and write timing statistics to benchmark.json.
int run_benchmark_mode(const CliOptions &options, const cv::Mat &image,
                       const SdkPreflight &gate);
void save_cli_outputs(const CliOptions &options, const CliInputs &inputs,
                      const Result &result);
} // namespace yoloe
