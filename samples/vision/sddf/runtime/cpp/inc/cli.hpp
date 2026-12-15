#pragma once
#include "detect.hpp"

namespace sddf {
struct Options {
    std::string model, image, output = "sddf-results";
    std::vector<std::string> labels;
    float threshold = .001f;
    int streams = 1, frames = 0, warmup = 8;
    bool dry_run = false, show_score = false, done = false;
};
/** Resolve a release variant and check its SHA-256, or use an explicit model. */
Options parse(int argc, char **argv);
/** Write labeled detections and an annotated JPEG. */
void save(const Options &opt, const cv::Mat &image, const Results &results);
/** Time independent streams over the same decoded input. */
void benchmark(const Options &opt, const cv::Mat &image);
}  // namespace sddf
