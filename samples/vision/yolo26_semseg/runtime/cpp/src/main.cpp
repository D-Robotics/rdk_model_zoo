#include "cli.hpp"
#include <algorithm>
#include <iostream>
#include <string_view>

int main(int argc, char **argv) {
  try {
    // Allow help anywhere on the command line before requiring model paths.
    if (std::any_of(argv + 1, argv + argc, [](std::string_view arg) {
          return arg == "--help" || arg == "-h";
        })) {
      std::cout << "--model-path FILE --test-img FILE [--output IDs.png] "
                   "[--no-save] [--benchmark --pipeline-streams 1|2 --warmup N "
                   "--runs N --rounds N --json FILE --opencv-threads all|N "
                   "--runtime-source-sha256 HEX --executable-sha256 HEX]\n";
      return 0;
    }

    // Resolve conflicting single-image and timing flags before opening the SDK.
    return yolo::execute(yolo::parse(argc, argv));
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 2;
  }
}
