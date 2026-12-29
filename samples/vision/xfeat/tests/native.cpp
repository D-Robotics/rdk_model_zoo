// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "matching.hpp"
#include <cassert>
extern int live, failure;
static void testIncompleteTiles() {
  xfeat::Result a, b;
  a.descriptors.resize(5);
  b.descriptors.resize(11);
  a.keypoints.resize(5);
  b.keypoints.resize(11);
  a.descriptors[0][0] = a.descriptors[4][0] = 1;
  b.descriptors[8][0] = b.descriptors[9][0] = 1;
  a.descriptors[2][1] = b.descriptors[10][1] = 1;
  auto r = xfeat::match(a, b, 1.);
  assert(r.indices.size() == 2);
  assert(r.indices[0] == cv::Vec2i(0, 8));
  assert(r.indices[1] == cv::Vec2i(2, 10));
  assert(xfeat::match(b, a).indices[0] == cv::Vec2i(8, 0));
  assert(xfeat::match(a, {}).indices.empty());
}
int main() {
  testIncompleteTiles();
  std::string path = std::string(BOARD) == "x5" ? "xfeat.bin" : "xfeat.hbm";
  for (failure = 0; failure <= 7; failure++) {
    bool threw = false;
    try {
      xfeat::XFeat model(path, BOARD);
      cv::Mat bgr(161, 301, CV_8UC3, cv::Scalar(0));
      auto prepared = model.preprocess(bgr);
      auto raw = model.infer(prepared);
      auto r = model.postprocess(raw, prepared.context);
      assert(r.descriptors == model.predict(bgr).descriptors);
      assert(r.keypoints.size() == 4);
      assert(xfeat::match(r, r).indices.size() == 4);
      raw[0].setTo(0);
      assert(r.descriptors == model.predict(bgr).descriptors);
    } catch (const std::exception &) {
      threw = true;
    }
    assert(threw == (failure != 0));
    assert(live == 0);
  }
}
