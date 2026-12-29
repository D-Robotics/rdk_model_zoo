// Copyright (c) 2026 D-Robotics. SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"
#include <iostream>

int main(int argc, char **argv) {
  try {
    auto options = yoloe::parse_cli(argc, argv);
    if (options.help) {
      std::cout << yoloe::cli_help();
      return 0;
    }
    // Check the board and file digests before decoding inputs or creating output.
    auto gate = yoloe::make_preflight(options.model_sha256, options.label_path);
    gate(options.model);
    auto inputs = yoloe::load_cli_inputs(options);
    if (options.save_result) yoloe::create_output_directory(options.output);
    // Benchmark pipelines own one model per stream, so avoid allocating a demo model first.
    if (options.streams)
      return yoloe::run_benchmark_mode(options, inputs.image, gate);
    // Normal inference needs one prediction, with optional rendering outside the model.
    const auto &image = inputs.image;
    yoloe::Detector model(options.model, options.config, gate);
    const auto result = model.predict(image);
    if (!options.save_result) {
      std::cout << result.size() << " instances\n";
      return 0;
    }
    yoloe::save_cli_outputs(options, inputs, result);
    std::cout << "Saved " << result.size() << " instances to " << options.output
              << "/report.json\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    return 2;
  }
}
