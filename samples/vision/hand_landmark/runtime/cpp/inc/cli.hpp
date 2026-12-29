// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pipeline.hpp"
namespace hand {
/// CLI paths and output policy, separate from the inference thresholds.
struct Options {
  Config config;
  std::string palm, landmark, image, target = "auto", output = "outputs";
  bool skip = false, no_save = false, list = false, dry = false, help = false;
};
Options parse(const std::vector<std::string> &args);
/// Return true when a host-only request has already printed its response.
bool preview(const Options &options);
cv::Mat load(const std::string &path);
void deliver(const Options &options, const std::vector<Hand> &hands);
} // namespace hand
