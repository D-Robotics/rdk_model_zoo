// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0

#include "cli.hpp"
#include "reid.hpp"

#include <algorithm>
#include <iostream>
#include <string_view>
#include <thread>

int main(int argc, char **argv) {
  try {
    // Help takes precedence even when other arguments are incomplete.
    if (std::any_of(argv + 1, argv + argc, [](std::string_view arg) {
          return arg == "--help" || arg == "-h";
        })) {
      std::cout << "--model-path FILE --test-img FILE [--output FILE.json] [--resize-type 0] "
                   "[--no-save] [--benchmark --pipeline-streams 1|2 --warmup N "
                   "--runs N --rounds N --json FILE --opencv-threads all|N "
                   "--runtime-source-sha256 HEX --executable-sha256 HEX]\n";
      return 0;
    }

    const auto options = yolo::parse(argc, argv);
    // The benchmark owns one model per stream and times each stage.
    if (options.timing)
      return yolo::execute(options);

    // Decode and check the output path before acquiring the SDK session.
    const int online_threads = std::max(1u, std::thread::hardware_concurrency());
    const auto image = yolo::detail::load_image(options, online_threads);
    yolo::Yolo26ReID model(options.model);
    const auto embedding = model.predict(image);
    yolo::detail::write_embedding(options, embedding);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 2;
  }
}
