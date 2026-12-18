// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "retrieval.hpp"
int main() {
  cv::Mat image(224, 448, CV_8UC3, cv::Scalar(0, 0, 0));
  image(cv::Rect(112, 0, 224, 224)).setTo(cv::Scalar(255, 0, 128));
  auto data = retrieval::prepare(image);
  if (data.size() != 150528 || data[0] != 128.f / 255 || data.back() != 1) return 1;
  cv::Mat gallery = cv::Mat::eye(12, 512, CV_32F);
  std::vector<float> query(512);
  query[11] = 2;
  query[10] = 2;
  if (retrieval::rank(query.data(), gallery) != std::vector<int>({10,11,0,1,2,3,4,5,6,7})) return 2;
  query[10] = query[11] = 0;
  try { retrieval::rank(query.data(), gallery); }
  catch (const std::runtime_error&) { return 0; }
  return 3;
}
