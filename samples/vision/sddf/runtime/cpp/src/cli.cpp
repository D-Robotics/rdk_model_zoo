#include "cli.hpp"
#include "sha256.h"
#include <cjson/cJSON.h>
#include <dnn/hb_dnn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <opencv2/dnn.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace sddf {
namespace fs = std::filesystem;
namespace {
using Json = std::unique_ptr<cJSON, decltype(&cJSON_Delete)>;
using Clock = std::chrono::steady_clock;
using Stamp = Clock::time_point;
using Times = std::array<double, 4>;

Json read(const fs::path &path) {
    std::ifstream f(path);
    std::ostringstream text;
    text << f.rdbuf();
    Json root(cJSON_Parse(text.str().c_str()), cJSON_Delete);
    if (!cJSON_IsArray(root.get())) throw std::runtime_error("Invalid JSON " + path.string());
    return root;
}

std::string field(cJSON *obj, const char *key) {
    auto str = cJSON_GetStringValue(cJSON_GetObjectItemCaseSensitive(obj, key));
    if (!str) throw std::runtime_error("Invalid variant manifest");
    return str;
}

std::ofstream writer(const fs::path &path) {
    std::ofstream f;
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.open(path);
    f << std::setprecision(12);
    return f;
}

double ms(Stamp a, Stamp b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

void statistics(std::ostream &f, std::vector<double> v) {
    std::sort(v.begin(), v.end());
    // Use nearest-rank percentiles for the per-frame latency samples.
    auto p = [&](double q) { return v.at(size_t(std::ceil(q*v.size())) - 1); };
    f << "{\"mean\":" << std::accumulate(v.begin(), v.end(), 0.) / v.size()
      << ",\"p50\":" << p(.5) << ",\"p95\":" << p(.95)
      << ",\"min\":" << v.front() << ",\"max\":" << v.back() << "}";
}
}  // namespace

Options parse(int argc, char **argv) {
    Options opt;
    // Resolve bundled assets from the CMake sample path regardless of the caller's directory.
    fs::path root(SAMPLE_DIR);
    opt.image = root / "test_data/owl.jpg";
    std::string scale = "s", target = "x5";
    bool list = false;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--list-models") { list = true; continue; }
        if (key == "--show-score") { opt.show_score = true; continue; }
        if (key == "--dry-run") { opt.dry_run = true; continue; }
        if (key == "--help" || key == "-h") {
            std::cout << "sddf [--target x5] [--variant s|m|l] [--show-score]\n"
                      << "  [--model FILE] [--image FILE] [--threshold SCORE] [--output DIR]\n"
                      << "  [--streams 1|2 --frames N --warmup N] [--dry-run] [--list-models]\n";
            opt.done = true;
            return opt;
        }

        // Switches above consume no value. All remaining options use a separate token.
        if (++i >= argc) throw std::invalid_argument("Missing value for " + key);
        std::string value = argv[i];
        size_t used = value.size();
        if (key == "--variant") scale = value;
        else if (key == "--target") target = value;
        else if (key == "--image") opt.image = value;
        else if (key == "--output") opt.output = value;
        else if (key == "--model") opt.model = value;
        else if (key == "--threshold") opt.threshold = std::stof(value, &used);
        else if (key == "--streams") opt.streams = std::stoi(value, &used);
        else if (key == "--frames") opt.frames = std::stoi(value, &used);
        else if (key == "--warmup") opt.warmup = std::stoi(value, &used);
        else throw std::invalid_argument("Unknown argument " + key);
        // Reject trailing characters that stoi and stof leave unparsed.
        if (used != value.size()) throw std::invalid_argument("Invalid number for " + key);
    }

    // Zero frames selects single-image mode. Each timed stream needs at least one frame.
    if (target != "x5" || !(opt.threshold > 0 && opt.threshold < 1) ||
        opt.streams < 1 || opt.streams > 2 || opt.frames < 0 || opt.warmup < 1 ||
        (opt.frames < opt.streams && (opt.frames || opt.streams > 1)))
        throw std::invalid_argument("Invalid target, threshold, streams or frame count");

    // Use the same manifest for listing, variant selection and release hash checks.
    auto variants = read(root / "model/variants.json");
    cJSON *row = nullptr;
    std::string name, hash;
    cJSON_ArrayForEach(row, variants.get()) {
        if (list) std::cout << field(row,"size") << " " << field(row,"precision") << " "
                            << field(row,"bin") << " " << field(row,"sha256") << "\n";
        if (field(row,"size") == scale) {
            name = field(row,"bin");
            hash = field(row,"sha256");
        }
    }
    if (list) { opt.done = true; return opt; }
    if (name.empty()) throw std::invalid_argument("Unknown variant");

    // Skip release checks for a dry run, but always require an explicit BIN to exist.
    if (opt.model.empty()) {
        opt.model = root / "model" / name;
        if (!opt.dry_run && rdk::sha256_file(opt.model) != hash)
            throw std::runtime_error("Check release BIN: " + opt.model);
    } else if (!fs::is_regular_file(opt.model)) throw std::runtime_error("Missing " + opt.model);

    // Labels follow the fixed order of the 87 embedded text features.
    auto names = read(root / "test_data/classes.json");
    cJSON_ArrayForEach(row, names.get()) {
        if (!cJSON_IsString(row)) throw std::runtime_error("Invalid label");
        opt.labels.emplace_back(row->valuestring);
    }
    if (opt.labels.size() != 87) throw std::runtime_error("Expected 87 labels");
    if (!opt.dry_run) fs::create_directories(opt.output);
    return opt;
}

void save(const Options &opt, const cv::Mat &image, const Results &results) {
    auto f = writer(fs::path(opt.output) / "detections.json");
    auto canvas = image.clone();
    std::vector<cv::Rect2d> boxes;
    std::vector<float> scores;

    // Serialize all per-class results as corner pairs before filtering the preview.
    f << "[";
    for (const auto &d : results) {
        if (!boxes.empty()) f << ",";
        boxes.push_back(d.box);
        scores.push_back(d.score);
        f << "\n{\"cls\":" << d.class_id << ",\"label\":" << std::quoted(opt.labels.at(d.class_id))
          << ",\"score\":" << d.score << ",\"xyxy\":[" << d.box.x << "," << d.box.y
          << "," << d.box.br().x << "," << d.box.br().y << "]}";
    }
    f << "\n]\n";
    f.close();

    // Suppress competing labels across classes only for the annotated image.
    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, 0, 0.5f, keep);
    for (size_t i = 0; i < std::min<size_t>(20, keep.size()); ++i) {
        auto &d = results[keep[i]];
        cv::Scalar color(90, 255, 206);
        cv::rectangle(canvas, d.box.tl(), d.box.br(), color, 3);
        std::string text = opt.labels.at(d.class_id);
        if (opt.show_score) text += cv::format(" %.2f%%", 100.0 * d.score);
        cv::putText(canvas, text,
                    {cvRound(d.box.x), std::max(20, cvRound(d.box.y)-8)},
                    cv::FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv::LINE_AA);
    }
    if (!cv::imwrite(fs::path(opt.output) / "result.jpg", canvas))
        throw std::runtime_error("Cannot save result.jpg");
    std::cout << results.size() << " detections saved in " << opt.output << '\n';
}

void benchmark(const Options &opt, const cv::Mat &image) {
    cv::setNumThreads(cv::getNumberOfCPUs());

    // Give each stream its own SDK buffers and warm it up before timing.
    std::vector<std::unique_ptr<SDDFDetector>> models;
    for (int i = 0; i < opt.streams; ++i) {
        models.emplace_back(std::make_unique<SDDFDetector>(opt.model, opt.threshold));
        for (int j = 0; j < opt.warmup; ++j) models.back()->predict(image);
    }
    std::vector<Times> times(opt.frames);
    std::vector<size_t> counts(opt.frames);
    std::vector<std::future<void>> workers;

    // Hold workers at a common gate to exclude thread creation from wall time.
    std::promise<void> start;
    auto gate = start.get_future().share();
    std::vector<std::promise<void>> ready(opt.streams);
    std::vector<Stamp> ends(opt.streams);
    for (int i = 0; i < opt.streams; ++i) {
        workers.emplace_back(std::async(std::launch::async, [&, i, gate] {
            ready[i].set_value();
            gate.get();
            // Distribute frame indices round-robin so each timing slot has one writer.
            for (int j = i; j < opt.frames; j += opt.streams) {
                auto t0 = Clock::now();
                auto input = SDDFDetector::preprocess(image);
                auto t1 = Clock::now();
                auto raw = models[i]->infer(input);
                auto t2 = Clock::now();
                auto result = models[i]->postprocess(raw, input.geometry);
                auto t3 = Clock::now();
                times[j] = {ms(t0,t1), ms(t1,t2), ms(t2,t3), ms(t0,t3)};
                counts[j] = result.size();
                ends[i] = t3;
            }
        }));
    }

    // Measure throughput from gate release to the last completed postprocess call.
    for (auto &r : ready) r.get_future().get();
    auto begin = Clock::now();
    start.set_value();
    for (auto &worker : workers) worker.get();
    double wall = ms(begin, *std::max_element(ends.begin(), ends.end()));

    // Write frame samples and aggregate percentiles outside the timed interval.
    auto csv = writer(fs::path(opt.output) / "frames.csv");
    csv << "frame,stream,preprocess_ms,runtime_ms,postprocess_ms,end_to_end_ms,detections\n";
    for (int j = 0; j < opt.frames; ++j) {
        csv << j << ',' << j % opt.streams;
        for (double v : times[j]) csv << ',' << v;
        csv << ',' << counts[j] << '\n';
    }
    csv.close();
    auto f = writer(fs::path(opt.output) / "timings.json");
    f << "{\"pipeline_streams\":" << opt.streams << ",\"runtime_submission_threads\":" << opt.streams
      << ",\"frames\":" << opt.frames << ",\"opencv_threads\":" << cv::getNumThreads()
      << ",\"opencv_version\":\"" << CV_VERSION << "\",\"runtime_version\":\"" << hbDNNGetVersion()
      << "\",\"wall_ms\":" << wall << ",\"fps\":" << 1000.*opt.frames/wall;
    int k = 0;
    for (auto key : {"preprocess", "runtime", "postprocess", "end_to_end"}) {
        std::vector<double> values;
        for (auto &row : times) values.push_back(row[k]);
        ++k;
        f << ",\"" << key << "_ms\":";
        statistics(f, values);
    }
    f << "}\n";
    f.close();
    std::cout << opt.frames << " frames, " << 1000.*opt.frames/wall << " fps\n";
}
}  // namespace sddf
