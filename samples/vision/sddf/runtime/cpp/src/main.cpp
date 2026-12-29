#include "cli.hpp"
#include <iostream>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char **argv) {
    try {
        auto opt = sddf::parse(argc, argv);
        // Help and model listing finish before image decoding or model loading.
        if (opt.done) return 0;
        auto image = cv::imread(opt.image);
        if (image.empty()) throw std::runtime_error("Cannot read image: " + opt.image);

        // Dry runs need only the static preprocessor. Benchmarks create one detector per stream.
        if (opt.dry_run) {
            auto input = sddf::SDDFDetector::preprocess(image);
            std::cout << "NV12 bytes: " << input.nv12.size() << '\n';
        } else if (opt.frames > 0) {
            sddf::benchmark(opt, image);
        } else {
            sddf::SDDFDetector detector(opt.model, opt.threshold);
            auto results = detector.predict(image);
            sddf::save(opt, image, results);
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "SDDF: " << e.what() << '\n';
        return 1;
    }
}
