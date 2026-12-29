// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include <iostream>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char **argv) try {
  auto options = xfeat::parse(argc, argv);
  // Help, listing and dry runs exit before image decoding or SDK allocation.
  if (options.preview || options.list)
    return 0;
  auto read = [](const std::string &path) {
    auto image = cv::imread(path);
    if (image.empty())
      throw std::runtime_error("Cannot read " + path);
    return image;
  };
  auto a = read(options.image0);
  cv::Mat b;
  if (!options.image1.empty())
    b = read(options.image1);
  xfeat::XFeat model(options.model, options.target, options.limit);
  auto features = model.predict(a);
  xfeat::Matches matches;
  // Owned first-frame features remain valid while the second pass reuses the graph.
  if (!b.empty()) {
    matches = xfeat::match(features, model.predict(b), options.cosine,
                           options.threshold);
  }
  xfeat::deliver(options, features, matches, a, b);
  return 0;
} catch (const std::exception &e) {
  std::cerr << "XFeat: " << e.what() << '\n';
  return 1;
}
