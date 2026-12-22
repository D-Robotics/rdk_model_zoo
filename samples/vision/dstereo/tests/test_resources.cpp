// Copyright (c) 2026 D-Robotics Corporation
// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include <cassert>
extern int live, failure;
int main() {
  auto o = ds::parse({});
  cv::Mat a(4, 4, CV_8UC3, cv::Scalar::all(0));
  for (failure = 1; failure <= 6; failure++) {
    if ((failure == 4 || failure == 6) && std::string(BOARD) != "s100")
      continue;
    o = ds::parse({"--variant", std::string(BOARD) == "x5" ? "v2.7" : "v2.4"});
    try {
      ds::DStereoEstimator m(o.spec, o.model);
      m.predict(a, a);
      assert(false);
    } catch (const std::runtime_error &e) {
      if (failure == 4)
        assert(std::string(e.what()).find("Missing disp") != std::string::npos);
      if (failure == 6)
        assert(std::string(e.what()).find("auxiliary capacity") !=
               std::string::npos);
    }
    assert(live == 0);
  }
}
