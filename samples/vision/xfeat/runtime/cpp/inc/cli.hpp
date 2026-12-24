// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "matching.hpp"
namespace xfeat {
struct Options {
  std::string model, target = "auto", image0, image1, output = "outputs";
  bool save = true, preview = false, list = false;
  int limit = 1024;
  double cosine = .82, threshold = 3;
};
Options parse(int argc, char **argv);
void deliver(const Options &, const Result &, const Matches &, const cv::Mat &,
             const cv::Mat &);
} // namespace xfeat
