// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0

#include "cli.hpp"
#include "semseg.hpp"

#include <algorithm>
#include <iostream>
#include <string_view>

int main(int argc, char **argv) {
  try {
    // Help takes precedence even if another argument is invalid.
    if (std::any_of(argv + 1, argv + argc, [](std::string_view arg) {
          return arg == "--help" || arg == "-h";
        })) {
      std::cout << "--model-path FILE --test-img FILE [--output IDs.png] "
                   "[--no-save] [--opencv-threads all|N] "
                   "[--benchmark --pipeline-streams 1|2 --warmup N "
                   "--runs N --rounds N --json FILE]\n";
      return 0;
    }

    const auto options = yolo::parse(argc, argv);
    const auto image = yolo::load_image(options);
    if (options.timing)
      return yolo::benchmark(options, image);

    yolo::Yolo26SemSeg model(options.model);
    const auto labels = model.predict(image);
    if (options.save)
      yolo::save_labels(options.output, labels);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
