// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include <iostream>
#include <opencv2/imgcodecs.hpp>
int main(int argc, char **argv) try {
  auto options = pose::parse(argc, argv);
  // Information-only requests need neither a decoded image nor SDK buffers.
  if (options.preview || options.list)
    return 0;
  auto image = cv::imread(options.image);
  if (image.empty())
    throw std::runtime_error("Cannot read image");
  pose::RTMPose model(options.model, options.target, options.variant);
  std::vector<pose::Result> results;
  // Reuse the session and defer drawing until every crop has used the original image.
  for (auto box : options.boxes)
    results.push_back(model.predict(image, box));
  pose::deliver(options, image, results);
  return 0;
} catch (const std::exception &e) {
  std::cerr << "RTMPose: " << e.what() << '\n';
  return 1;
}
