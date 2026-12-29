// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0

#include "cli.hpp"

#include <iostream>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char **argv) {
  try {
    // Print concise usage when requested directly.
    if (argc == 2 &&
        (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
      std::cout << "dstereo [--target auto|x5|s100|s600] [--variant "
                   "auto|v2.4|v2.7|v3.1] "
                   "[--model FILE] [--left FILE] [--right FILE] [--output-dir "
                   "DIR] [--fx PIXELS --baseline METRES] [--vis-max-disp "
                   "PIXELS] [--list-models] [--dry-run]\n";
      return 0;
    }

    // Step 1: Parse CLI options and handle --list-models / --dry-run early.
    auto options = ds::parse({argv + 1, argv + argc});
    if (ds::describe(options)) {
      return 0;
    }

    // Step 2: Load the model, decode the stereo pair, run predict(), and save.
    ds::DStereoEstimator model(options.spec, options.model);
    auto left = cv::imread(options.left, cv::IMREAD_COLOR);
    auto right = cv::imread(options.right, cv::IMREAD_COLOR);
    auto result = model.predict(left, right, options.fx, options.baseline);
    ds::save(options, result);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
