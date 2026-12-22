// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pose.hpp"
namespace pose {
struct Options {
  std::string target = "auto", variant = "body-17", model, image,
              output = "outputs";
  double threshold = .3;
  bool save = true, preview = false, list = false;
  std::vector<std::optional<Box>> boxes;
};
Options parse(int argc, char **argv);
void deliver(const Options &options, cv::Mat image,
             const std::vector<Result> &results);
} // namespace pose
