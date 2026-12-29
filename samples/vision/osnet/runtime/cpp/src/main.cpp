// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"

#include <exception>
#include <iostream>

int main(int argc, char **argv) {
    try {
        const auto options = osnet::parse_options(argc, argv);
        const auto fixtures = osnet::load_fixtures(options);
        osnet::OSNet model({options.model_path, options.benchmark});
        const auto prediction = model.predict(fixtures.front().crop);
        osnet::run_benchmark(options, fixtures, model, prediction);
        std::cout << "Verified " << fixtures.size() << " crops, wrote " << options.output_path
                  << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "OSNet: " << error.what() << '\n';
        return 1;
    }
}
