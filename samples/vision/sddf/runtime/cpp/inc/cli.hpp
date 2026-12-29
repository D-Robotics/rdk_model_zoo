/** @file
 * @brief Command-line options, single-image results and benchmark output.
 */
#pragma once
#include "detect.hpp"

namespace sddf {

/** Resolved paths and execution settings for the X5 CLI. */
struct Options {
    std::string model;                    ///< Release or custom BIN path.
    std::string image;                    ///< Image decoded once for all streams.
    std::string output = "sddf-results";  ///< Destination for results or timings.
    std::vector<std::string> labels;      ///< Names in OVCOD-D class order.
    float threshold = .001f;              ///< Exclusive sigmoid score cutoff.
    int streams = 1;                      ///< Independent benchmark sessions (1 or 2).
    int frames = 0;                       ///< Total timed frames, zero for single-image mode.
    int warmup = 8;                       ///< Untimed predictions per session.
    bool dry_run = false;                 ///< Stop after packing the image.
    bool show_score = false;              ///< Draw percentages on the preview.
    bool done = false;                    ///< Help or model listing completed.
};

/** Resolve release files or an explicit BIN and validate execution options.
 * @throws std::invalid_argument For invalid arguments or an unknown variant.
 * @throws std::runtime_error For missing assets or a release hash mismatch.
 */
Options parse(int argc, char **argv);

/** Write labeled JSON and a filtered JPEG preview over the input BGR image. */
void save(const Options &opt, const cv::Mat &image, const Results &results);

/** Time independent streams on a decoded BGR image and write CSV and JSON. */
void benchmark(const Options &opt, const cv::Mat &image);
}  // namespace sddf
