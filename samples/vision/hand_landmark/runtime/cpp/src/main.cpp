// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include <iostream>
int main(int argc, char **argv) {
  try {
    auto options = hand::parse({argv + 1, argv + argc});
    if (hand::preview(options))
      return 0;
    auto image = hand::load(options.image);
    hand::HandPipeline model(options.palm, options.landmark);
    auto hands = model.predict(image, options.config);
    hand::deliver(options, hands);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
