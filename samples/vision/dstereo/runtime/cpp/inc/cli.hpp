// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "depth.hpp"
namespace ds {
/** Validated command options and resolved sample paths. */
struct Options {
  Spec spec;
  std::string model, left = SAMPLE "/test_data/left.png",
                     right = SAMPLE "/test_data/right.png",
                     dir = "dstereo-results";
  Number fx, baseline, maximum;
  bool list = false, dry = false;
};
/** Resolve a supported pair, rejecting incompatible model extensions. */
Options parse(const std::vector<std::string> &args);
/** Print preparation-only requests and report whether execution is complete. */
bool describe(const Options &options);
/** Save NumPy planes, previews and provenance. */
void save(const Options &options, const Result &result);
} // namespace ds
