// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#include "stereo_decode.hpp"

#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

int main(int argc, char **argv) {
  const bool siamese = argc == 4 && std::string(argv[3]) == "--siamese";
  if (argc != 3 && !siamese) {
    std::cerr << "Usage: stereo_replay PAIR.f32 PAIR.camera [--siamese]\n";
    return 2;
  }
  try {
    std::ifstream camera(argv[2]);
    const auto calibration = stereo::read_calibration(camera, siamese);
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::ifstream stream(argv[1], std::ios::binary);
    std::vector<float> raw((siamese ? 14 : 84) * 9828);
    if (!stream.read(reinterpret_cast<char *>(raw.data()), raw.size() * sizeof(float)) ||
        stream.peek() != std::char_traits<char>::eof() || stream.bad())
      throw std::runtime_error("Expected exactly one FP32 stereo tensor");
    for (float value : raw)
      if (!std::isfinite(value)) throw std::runtime_error("Non-finite stereo tensor");

    std::ostringstream rows;
    rows << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto &b : stereo::decode(raw.data(), raw.size(), calibration)) {
      rows << b.label;
      for (double value : {b.score, b.x, b.y, b.z, b.length, b.width, b.height, b.yaw}) {
        if (!std::isfinite(value)) throw std::runtime_error("Non-finite decoded box");
        rows << ' ' << value;
      }
      rows << '\n';
    }
    std::cout << rows.str();
    return std::cout.flush() ? 0 : 1;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
