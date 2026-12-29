// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pose.hpp"
namespace pose {
/// One graph and image shared by all boxes. The threshold affects drawing only.
struct Options {
  std::string target = "auto", variant = "body-17", model, image,
              output = "outputs";
  double threshold = .3;
  bool save = true, preview = false, list = false;
  std::vector<std::optional<Box>> boxes;
};

/// Resolve the build target and parse boxes in source pixel order.
Options parse(int argc, char **argv);

/// Print all poses as JSON and optionally draw into the shared image buffer.
void deliver(const Options &options, cv::Mat image,
             const std::vector<Result> &results);
} // namespace pose
