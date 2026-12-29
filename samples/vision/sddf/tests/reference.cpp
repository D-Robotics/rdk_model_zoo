// Batch fixture for check_board.py. Reuse the production detector.
#include "detect.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/imgcodecs.hpp>

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    try {
        sddf::SDDFDetector detector(argv[1], .001f);
        std::ofstream out(argv[2]);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << std::setprecision(12);
        std::string path;
        while (std::getline(std::cin, path)) {
            auto results = detector.predict(cv::imread(path));
            out << "[";
            bool first = true;
            for (auto &d : results) {
                if (!first) out << ",";
                out << "[" << d.class_id << "," << d.score << "," << d.box.x << "," << d.box.y
                    << "," << d.box.br().x << "," << d.box.br().y << "]";
                first = false;
            }
            out << "]\n";
        }
        out.close();
    } catch (const std::exception &e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
}
