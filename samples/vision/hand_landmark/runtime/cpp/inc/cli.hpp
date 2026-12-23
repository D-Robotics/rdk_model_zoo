// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pipeline.hpp"
namespace hand {
struct Options {
  Config config;
  std::string palm, landmark, image, target = "auto", output = "outputs";
  bool skip = false, no_save = false, list = false, dry = false, help = false;
};
Options parse(const std::vector<std::string> &args);
bool preview(const Options &options);
cv::Mat load(const std::string &path);
void deliver(const Options &options, const std::vector<Hand> &hands);
} // namespace hand
