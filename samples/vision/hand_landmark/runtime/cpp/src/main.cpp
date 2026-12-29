// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include <iostream>
int main(int argc, char **argv) {
  try {
    auto options = hand::parse({argv + 1, argv + argc});
    // Handle help, model listing and dry-run before reading files or opening graphs.
    if (hand::preview(options))
      return 0;
    auto image = hand::load(options.image);
    hand::HandPipeline model(options.palm, options.landmark);
    auto hands = model.predict(image, options.config);
    hand::deliver(options, hands);
  } catch (const std::exception &e) {
    // Keep stdout reserved for machine-readable predictions on inference runs.
    std::cerr << e.what() << '\n';
    return 1;
  }
}
