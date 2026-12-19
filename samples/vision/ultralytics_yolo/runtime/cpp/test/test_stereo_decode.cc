// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#include "stereo_decode.hpp"
#include <sstream>

int main() {
  std::stringstream params;
  params << "624 624 624 192 0.5";
  for (int i = 0; i < 64; ++i) params << " " << (i - 32);
  auto c = stereo::read_calibration(params);
  constexpr int n = 9828;
  std::vector<float> data(84 * n);
  auto run = [&] { return stereo::decode(data.data(), data.size(), c); };
  if (!run().empty()) return 1;
  for (int i = 0; i < 3; ++i) {
    data[i] = 780;
    data[n + i] = 192;
    data[2*n + i] = data[3*n + i] = 40;
    data[(i == 2 ? 6 : 4)*n + i] = .9f - .1f * i;
    data[7*n + i] = std::log(.25);
    data[12*n + i] = 1;
    data[15*n + i] = -.1f;
    data[16*n + i] = 1;
    data[49*n + i] = 100;
  }
  const auto boxes = run();
  if (boxes.size() != 2 || boxes[0].label != 0 || boxes[1].label != 2) return 2;
  const auto &b = boxes[0];
  if (std::abs(b.z - 1) > 1e-6 || std::abs(b.x - .25) > 1e-6 || b.y != 0 ||
      b.length != 3.9 || boxes[1].height != 1.7 ||
      std::abs(b.score - .9 * std::exp(-2.5)) > 1e-7 ||
      std::abs(b.yaw - (std::atan(.25) - std::atan(.1) - std::acos(-1.))) > 1e-6)
    return 3;
  try {
    stereo::read_calibration(params);
    return 4;
  } catch (const std::invalid_argument &) {}
  std::istringstream camera("624 624 312 94 0.5 2 0 4");
  const auto old = stereo::read_calibration(camera, true);
  data.resize(14 * n);
  data[11*n] = 1;
  data[12*n] = 0;
  data[13*n] = std::log(4.);
  const auto legacy = stereo::decode(data.data(), data.size(), old);
  if (legacy.size() != 2 || std::abs(legacy[0].score - .9) > 1e-6 ||
      std::abs(legacy[0].z - 2) > 1e-6 || std::abs(legacy[0].x - .25) > 1e-6 ||
      std::abs(legacy[0].y) > 1e-6 ||
      std::abs(legacy[0].yaw - (std::atan(.125) + std::acos(-1.) / 2)) > 1e-6)
    return 5;
  try {
    run();
    return 6;
  } catch (const std::invalid_argument &) {}
  try {
    std::istringstream bad("624 624 312 94 0.5 2 0 4 1");
    stereo::read_calibration(bad, true);
    return 7;
  } catch (const std::invalid_argument &) {}
  return 0;
}
