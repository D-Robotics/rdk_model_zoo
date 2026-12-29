// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "matching.hpp"

namespace osnet {
/// Positional arguments for verification and optional multi-stream timing.
struct Options {
    std::string model_path, images_path, reference_path, output_path;
    bool benchmark = false;
    int streams = 1;
    int warmup = 50;
    int runs = 1000;
    int rounds = 1;
};

/// Each crop has independent Pillow input bytes and raw SDK reference values.
struct Fixture {
    Crop crop;
    std::vector<int8_t> planes;
    Feature raw;
};

Options parse_options(int argc, char **argv);
std::vector<Fixture> load_fixtures(const Options &options);
/// Validate every instance before collecting stage timings and writing JSON.
void run_benchmark(const Options &options, const std::vector<Fixture> &fixtures, OSNet &model,
                   const Feature &first_prediction);
} // namespace osnet
