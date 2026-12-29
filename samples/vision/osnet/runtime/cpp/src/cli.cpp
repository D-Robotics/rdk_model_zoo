// SPDX-License-Identifier: Apache-2.0
#include "cli.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <fstream>
#include <future>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <unistd.h>

namespace osnet {
namespace {
using Clock = std::chrono::steady_clock;
using Fixtures = std::vector<Fixture>;

void require(bool ok, const std::string &message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

int parse_count(std::string_view text, int minimum) {
    int count = 0;
    const auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, count);
    require(result.ec == std::errc{} && result.ptr == end && count >= minimum,
            "Invalid count: " + std::string(text));
    return count;
}

template <typename T> void read_data(std::ifstream &file, T *dest, size_t count) {
    file.read(reinterpret_cast<char *>(dest), count * sizeof(T));
    require(bool(file), "Truncated or unreadable fixture/reference");
}

struct Verification {
    double max_error = 0;
    double max_norm_error = 0;
};

void verify(OSNet &model, const Fixtures &fixtures, Verification &checks,
            const Feature *prediction) {
    // Compare signed RGB separately so preprocessing errors cannot hide in feature tolerances.
    for (size_t index = 0; index < fixtures.size(); ++index) {
        const auto &fixture = fixtures[index];
        const auto prepared = model.preprocess(fixture.crop);
        require(prepared.planes == fixture.planes, "Preprocessing differs from Pillow");
        const auto raw = model.infer(prepared);
        for (int dim = 0; dim < kDimensions; ++dim) {
            const float expected = fixture.raw[dim];
            const double error = std::abs(raw[dim] - expected);
            if (!std::isfinite(error) || error > 5e-4 + 1e-4 * std::abs(expected)) {
                throw std::runtime_error("Reference mismatch at crop " + std::to_string(index) +
                                         ", dimension " + std::to_string(dim));
            }
            checks.max_error = std::max(checks.max_error, error);
        }
        const auto feature = model.postprocess(raw);
        if (index == 0 && prediction) {
            for (int dim = 0; dim < kDimensions; ++dim) {
                require(std::abs(feature[dim] - (*prediction)[dim]) <= 1e-5f, "Stage mismatch");
            }
        }
        const double squared =
            std::inner_product(feature.begin(), feature.end(), feature.begin(), 0.0);
        checks.max_norm_error = std::max(checks.max_norm_error, std::abs(std::sqrt(squared) - 1));
    }
    require(checks.max_norm_error < 1e-5, "L2 normalization failed");
}

double millis(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

double percentile(const std::vector<double> &sorted, double fraction) {
    const double position = (sorted.size() - 1) * fraction;
    const auto lower = static_cast<size_t>(position);
    const auto upper = std::min(lower + 1, sorted.size() - 1);
    return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

void stats(std::ostream &out, std::vector<double> values, bool benchmark) {
    const double mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    std::sort(values.begin(), values.end());
    // Keep the two JSON schemas consumed by the evaluator and original single-stream tools.
    if (benchmark) {
        out << "{\"mean\":" << mean << ",\"p50\":" << percentile(values, .5)
            << ",\"p95\":" << percentile(values, .95) << ",\"min\":" << values.front()
            << ",\"max\":" << values.back() << "}";
    } else {
        out << "{\"mean_ms\":" << mean << ",\"median_ms\":" << percentile(values, .5)
            << ",\"p95_ms\":" << percentile(values, .95)
            << ",\"p99_ms\":" << percentile(values, .99) << ",\"min_ms\":" << values.front()
            << ",\"max_ms\":" << values.back() << "}";
    }
}

template <class Operation> std::vector<double> measure(int runs, Operation operation) {
    std::vector<double> timings(runs);
    for (int index = 0; index < runs; ++index) {
        const auto start = Clock::now();
        operation(index);
        timings[index] = millis(start, Clock::now());
    }
    return timings;
}

void single_stream(std::ostream &out, const Options &options, OSNet &model,
                   const Fixtures &fixtures, const Verification &checks) {
    // Use one fixed input for native timing, then cycle crops for the full pipeline.
    const auto prepared = model.preprocess(fixtures.back().crop);
    for (int i = 0; i < options.warmup; ++i) {
        model.infer(prepared);
    }
    auto native = measure(options.runs, [&](int) { model.infer(prepared); });
    auto predict = [&](int index) { model.predict(fixtures[index % fixtures.size()].crop); };
    for (int i = 0; i < options.warmup; ++i) {
        predict(i);
    }
    auto pipeline = measure(options.runs, predict);
    auto preprocessing = measure(
        options.runs, [&](int index) { model.preprocess(fixtures[index % fixtures.size()].crop); });

    out << "{\n\"scope\":\"decoded RGB crop -> PIL-equivalent resize -> input packing -> cache "
           "clean -> synchronous infer -> cache invalidate -> output copy -> L2\",\n"
        << "\"excludes\":\"decode, detector, tracking/matching, model loading\",\n"
        << "\"batch\":1,\"threads\":1,\"warmup\":" << options.warmup << ",\"runs\":" << options.runs
        << ",\"verification_samples\":" << fixtures.size()
        << ",\"preprocess_exact\":true,\"feature_max_abs_error\":" << checks.max_error
        << ",\"l2_norm_max_error\":" << checks.max_norm_error << ",\n\"native_forward\":";
    stats(out, std::move(native), false);
    out << ",\n\"pipeline\":";
    stats(out, std::move(pipeline), false);
    out << ",\n\"preprocess\":";
    stats(out, std::move(preprocessing), false);
    out << "\n}\n";
}

using Frame = std::array<double, 4>;
struct Window {
    Clock::time_point start, end;
};

double time_round(const Options &options, const Fixtures &fixtures,
                  const std::vector<OSNet *> &models, Frame *frames) {
    for (auto *model : models) {
        for (int i = 0; i < options.warmup; ++i) {
            model->predict(fixtures[i % fixtures.size()].crop);
        }
    }

    // Futures join workers and propagate exceptions. Releasing the promise on
    // launch failure also wakes any workers already waiting for the start signal.
    std::vector<std::future<Window>> workers;
    workers.reserve(options.streams);
    std::vector<std::promise<void>> ready(options.streams);
    std::promise<void> signal;
    const auto start = signal.get_future().share();
    for (int stream = 0; stream < options.streams; ++stream) {
        workers.push_back(std::async(std::launch::async, [&, stream, start] {
            auto &model = *models[stream];
            ready[stream].set_value();
            start.get();
            const auto begin = Clock::now();
            for (int index = 0; index < options.runs; ++index) {
                const auto &crop = fixtures[index % fixtures.size()].crop;
                const auto t0 = Clock::now();
                const auto prepared = model.preprocess(crop);
                const auto t1 = Clock::now();
                const auto raw = model.infer(prepared);
                const auto t2 = Clock::now();
                model.postprocess(raw);
                const auto t3 = Clock::now();
                frames[size_t(stream) * options.runs + index] = {millis(t0, t1), millis(t1, t2),
                                                                 millis(t2, t3), millis(t0, t3)};
            }
            return Window{begin, Clock::now()};
        }));
    }
    // Start the common interval only once every worker is on its thread.
    for (auto &worker : ready) {
        worker.get_future().get();
    }
    signal.set_value();
    auto common = workers.front().get();
    for (size_t i = 1; i < workers.size(); ++i) {
        const auto window = workers[i].get();
        common.start = std::min(common.start, window.start);
        common.end = std::max(common.end, window.end);
    }
    return millis(common.start, common.end);
}

void multi_stream(std::ostream &out, const Options &options, const Fixtures &fixtures,
                  const std::vector<OSNet *> &models, const Verification &checks) {
    const auto streams = options.streams;
    const auto runs = options.runs;
    const auto rounds = options.rounds;
    const size_t per_round = size_t(streams) * runs;
    std::vector<Frame> frames;
    require(per_round <= frames.max_size() / rounds, "Too many timed frames");
    frames.resize(per_round * rounds);
    std::vector<double> walls(rounds);
    for (int round = 0; round < rounds; ++round) {
        walls[round] = time_round(options, fixtures, models, frames.data() + round * per_round);
    }

    // Throughput uses the common wall interval, including concurrent loop overhead.
    const double wall = std::accumulate(walls.begin(), walls.end(), 0.0);
    require(wall > 0, "Empty timing interval");
    out << "{\"tool\":\"osnet\",\"implementation\":\"native_cpp_neon\",\"timing_scope\":\"decoded_"
           "rgb_to_l2_feature\","
        << "\"core_id\":1,\"pipeline_streams\":" << streams
        << ",\"runtime_submission_threads\":" << streams
        << ",\"cpu_backend\":\"native\",\"cpu_thread_policy\":\"fixed\",\"cpu_worker_threads\":"
        << streams << ",\"online_cpu_threads\":" << sysconf(_SC_NPROCESSORS_ONLN)
        << ",\"warmup_frames_per_round\":" << options.warmup
        << ",\"warmup_scope\":\"per_worker_in_process\",\"rounds\":" << rounds
        << ",\"frames_per_round\":" << runs << ",\"timed_frames\":" << frames.size()
        << ",\"aggregate_wall_ms\":" << wall
        << ",\"throughput_fps\":" << frames.size() * 1000.0 / wall
        << ",\"functional\":{\"fixtures_per_worker\":" << fixtures.size()
        << ",\"preprocess_byte_exact\":true,\"max_feature_abs_error\":" << checks.max_error
        << ",\"max_l2_norm_error\":" << checks.max_norm_error << "},\"metrics_ms\":{";
    const char *names[] = {"preprocess", "runtime", "postprocess", "end_to_end"};
    for (int stage = 0; stage < 4; ++stage) {
        std::vector<double> values;
        values.reserve(frames.size());
        for (const auto &frame : frames) {
            values.push_back(frame[stage]);
        }
        if (stage) {
            out << ',';
        }
        out << '"' << names[stage] << "\":";
        stats(out, std::move(values), true);
    }
    out << "},\"round_wall_ms\":[";
    for (size_t i = 0; i < walls.size(); ++i) {
        if (i) {
            out << ',';
        }
        out << walls[i];
    }
    out << "],\"raw_frame_ms\":[";
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto &frame = frames[i];
        if (i) {
            out << ',';
        }
        out << '[' << frame[0] << ',' << frame[1] << ',' << frame[2] << ',' << frame[3] << ']';
    }
    out << "],\"raw_frame_order\":\"round,worker,frame\"}\n";
}
} // namespace

Options parse_options(int argc, char **argv) {
    const bool benchmark = argc > 1 && std::string_view(argv[1]) == "--benchmark";
    require(benchmark ? argc == 10 : (argc == 5 || argc == 6),
            "Usage: osnet [--benchmark] MODEL images.dat reference.f32 result.json "
            "[RUNS | STREAMS WARMUP RUNS ROUNDS]");
    const auto args = argv + (benchmark ? 2 : 1);
    Options options{args[0], args[1], args[2], args[3], benchmark};
    if (benchmark) {
        options.streams = parse_count(args[4], 1);
        require(options.streams <= 2, "Expected one or two streams");
        options.warmup = parse_count(args[5], 0);
        options.runs = parse_count(args[6], 1);
        options.rounds = parse_count(args[7], 1);
    } else if (argc == 6) {
        options.runs = parse_count(args[4], 1);
    }
    return options;
}

Fixtures load_fixtures(const Options &options) {
    std::ifstream images(options.images_path, std::ios::binary);
    std::ifstream reference(options.reference_path, std::ios::binary);
    uint32_t count = 0;
    read_data(images, &count, 1);
    require(count > 0 && count <= 1000, "Invalid fixture count");
    Fixtures fixtures(count);
    for (auto &fixture : fixtures) {
        auto &crop = fixture.crop;
        read_data(images, &crop.width, 1);
        read_data(images, &crop.height, 1);
        require(crop.width > 0 && crop.height > 0 && crop.width <= 16384 && crop.height <= 16384,
                "Invalid fixture dimensions");
        crop.rgb.resize(size_t(crop.width) * crop.height * 3);
        fixture.planes.resize(kPixels * 3);
        read_data(images, crop.rgb.data(), crop.rgb.size());
        read_data(images, fixture.planes.data(), fixture.planes.size());
        read_data(reference, fixture.raw.data(), fixture.raw.size());
    }
    return fixtures;
}

void run_benchmark(const Options &options, const Fixtures &fixtures, OSNet &model,
                   const Feature &first_prediction) {
    Verification checks;
    verify(model, fixtures, checks, &first_prediction);
    std::unique_ptr<OSNet> second;
    std::vector<OSNet *> models{&model};
    if (options.streams == 2) {
        second = std::make_unique<OSNet>(OSNetConfig{options.model_path, true});
        verify(*second, fixtures, checks, nullptr);
        models.push_back(second.get());
    }
    std::ofstream out(options.output_path);
    require(bool(out), "Cannot open result path");
    out << std::setprecision(12);
    if (options.benchmark) {
        multi_stream(out, options, fixtures, models, checks);
    } else {
        single_stream(out, options, model, fixtures, checks);
    }
    out.close();
    require(bool(out), "Failed writing result");
}
} // namespace osnet
