// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include <iostream>
#include <opencv2/imgcodecs.hpp>
int main(int argc, char **argv) {
  try {
    if (argc == 2 &&
        (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
      std::cout << "dstereo [--target auto|x5|s100|s600] [--variant "
                   "auto|v2.4|v2.7|v3.1] "
                   "[--model FILE] [--left FILE] [--right FILE] [--output-dir "
                   "DIR] [--fx PIXELS --baseline METRES] [--vis-max-disp "
                   "PIXELS] [--list-models] [--dry-run]\n";
      return 0;
    }
    auto options = ds::parse({argv + 1, argv + argc});
    if (ds::describe(options))
      return 0;
    ds::DStereoEstimator model(options.spec, options.model);
    auto left = cv::imread(options.left, cv::IMREAD_COLOR);
    auto right = cv::imread(options.right, cv::IMREAD_COLOR);
    auto result = model.predict(left, right, options.fx, options.baseline);
    ds::save(options, result);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
