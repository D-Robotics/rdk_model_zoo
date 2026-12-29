// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
// Replay the same unquantized heads as Python without requiring an ONNX C++
// binding.
#include "cli.hpp"
#include "sha256.h"
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  xfeat::Options options;
  options.save = false;
  options.model = argv[1];
  xfeat::XFeat net(options.model, BOARD);
  std::ifstream input(argv[2], std::ios::binary);
  input.exceptions(std::ios::badbit | std::ios::failbit);
  auto image = cv::imread(argv[3]);
  auto prep = net.preprocess(image);
  for (auto &plane : prep.planes)
    std::cout << rdk::sha256_hex(plane.data, plane.total()) << "\n";
  auto read = [&]() {
    xfeat::Heads heads;
    int i = 0;
    for (int c : {64, 65, 1}) {
      auto &head = heads[i++];
      head.create(c * 60, 80, CV_32F);
      input.read(reinterpret_cast<char *>(head.data),
                 head.total() * sizeof(float));
    }
    return net.postprocess(heads, prep.context);
  };
  auto a = read(), b = read();
  xfeat::deliver(options, a, {}, image, {});
  xfeat::deliver(options, b, {}, image, {});
  xfeat::deliver(options, a, xfeat::match(a, b), image, image);
}
