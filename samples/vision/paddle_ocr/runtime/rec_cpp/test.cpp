// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "rec.hpp"
#include <limits>
int main() {
  if (rec::recognition_shape(18710, 4, true) != std::vector<int>{1, 40, 18710, 1}) return 8;
  for (bool x5 : {false, true}) {
    if (rec::recognition_shape(438, 3, x5) != std::vector<int>{1, 40, 438}) return 9;
  }
  try { rec::recognition_shape(18710, 4, false); return 10; }
  catch (const std::runtime_error&) {}
  try { rec::recognition_shape(18710, 2, true); return 11; }
  catch (const std::runtime_error&) {}
  const auto rgb = rec::orientation_input(cv::Mat(32, 40, CV_8UC3, cv::Scalar(0, 127, 255)));
  if (rgb.size() != 38400 || std::abs(rgb[0] - .515f/.229f) > 1e-6f ||
      std::abs(rgb[25600] + .406f/.225f) > 1e-6f) return 4;
  float probs[] = {.2f, .8f};
  if (rec::orientation(probs) != "180") return 5;
  probs[0] = .8f;
  if (rec::orientation(probs) != "0") return 6;
  std::vector<float> tiny(rec::steps * 4);
  tiny[1] = tiny[6] = 1;
  if (rec::decode(tiny.data(), 4, {"", "a", "a"}) != "aa") return 7;
  auto chw = rec::prepare(cv::Mat(49, 50, CV_8UC3, cv::Scalar(0, 255, 0)));
  if (chw.size() != 3 * rec::plane || chw[48] != -1 || chw[49] != 0 ||
      chw[rec::plane] != 1 || chw[2 * rec::plane] != -1) return 1;
  const int stride = rec::classes + 2;
  std::vector<float> values(rec::steps * stride);
  std::vector<std::string> vocab(rec::classes);
  vocab[1] = "字";
  vocab[2] = "!";
  for (int t : {0, 1, 3}) values[t * stride + 1] = 1;
  values[4 * stride + 2] = 1;
  values[rec::classes] = 99;
  if (rec::decode(values.data(), stride, vocab) != "字字!") return 2;
  values[0] = std::numeric_limits<float>::quiet_NaN();
  try { rec::decode(values.data(), stride, vocab); }
  catch (const std::runtime_error&) { return 0; }
  return 3;
}
