#include "cli.hpp"
#include <iostream>
int main(int argc, char **argv) {
  try {
    if (argc == 2 && std::string(argv[1]) == "--help") {
      std::cout << "--model-path FILE --test-img FILE [--output IDs.png] "
                   "[--no-save] [--benchmark --pipeline-streams 1|2 --warmup N "
                   "--runs N --rounds N --json FILE --opencv-threads all|N "
                   "--runtime-source-sha256 HEX --executable-sha256 HEX]\n";
      return 0;
    }
    return yolo::execute(yolo::parse(argc, argv));
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 2;
  }
}
