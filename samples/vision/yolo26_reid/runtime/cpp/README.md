English | [简体中文](README_cn.md)

# YOLO26 ReID · C++17

<a id="overview"></a>
## C++ inference

Save a 512-element L2-normalized embedding as JSON or measure one or two independent pipelines from in-memory BGR pixels. The input crop is stretched directly to 448×448; only `--resize-type 0` is accepted. `--no-save` disables every file write. The benchmark JSON describes embedding extraction and contains no detection thresholds.

<a id="directory"></a>
## Directory structure

`inc/` exposes `reid.hpp`, `cli.hpp` and `backend.hpp`. `src/` implements the stages, CLI, SDK backend and main entry. `run.sh` uses `launcher.py`.

<a id="supported-boards"></a>
## Supported boards and validation

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | bayese · .bin |
| s100 | nash-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashp · .hbm |

All 40 target/variant combinations are implemented. The downloader checks the byte count and SHA-256 of each model from public OSS. Prepare a matching artifact under `model/<target>/` before execution.

<a id="dependencies"></a>
## Dependencies

CMake 3.16+, C++17, OpenCV 4.x, X5 libdnn or S libdnn and hbucp, plus pthread, rt and dl. The host SDK-double tests also use OpenCV and Python 3.

<a id="build"></a>
## Model preparation and build

Native `RDK_TARGET=auto` calls Python `resolve_target()`. X5 sets `RDK_EXPECT_X5` and requires `dnn/hb_sys.h`. S100, S100P and S600 set `RDK_EXPECT_UCP` and require `hb_ucp_sys.h`. The header probe rejects both stacks visible, neither visible or a mismatch with the target. Cross builds require an explicit target and matching sysroot.

Run from this directory. The first command prepares the model.

```bash
bash ../../model/download.sh --target x5 --variant n
cmake -S . -B build/x5 -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build build/x5 -j2
```

The executable is written to `build/x5/yolo26_reid`. Use `build/s100`, `build/s100p` or `build/s600` for the other targets.

<a id="run"></a>
## Run or inspect without execution

```bash
bash run.sh --target x5 --dry-run
bash run.sh --target x5 --variant n --output embedding.json
bash run.sh --target x5 --variant n --no-save
bash run.sh --target x5 --variant n --benchmark --pipeline-streams 2 --warmup 20 --runs 200 --rounds 3 --json timing.json
```

`--build` compiles explicitly before running; otherwise the built executable is reused. `--dry-run` prints the resolved command without loading the SDK. `--output` requires a `.json` suffix in single-image mode and cannot be combined with `--benchmark`; use `--json` for benchmark output. The native parser rejects duplicate flags, missing values, malformed digests, `--resize-type` values other than `0` and benchmark values outside their valid ranges.

<a id="parameters"></a>
## Parameters

The default column lists the effective value after the launcher and native parser defaults are applied; the launcher forwards omitted native options unchanged.

| Option | Default | Meaning |
|---|---|---|
| `--target` | `auto` | RDK board identity: auto, x5, s100, s100p or s600 |
| `--variant` | `n` | Model variant including the five `-market` names |
| `--model-path` | `null` | Local artifact override |
| `--test-img` | `samples/vision/yolo26_reid/test_data/person.jpg` | Input BGR person crop |
| `--output` | `embedding.json` | Single-image JSON output path ending in `.json` |
| `--list-models` | `false` | Print release URLs, hashes, sizes and paths and exit |
| `--dry-run` | `false` | Resolve and print the command without execution |
| `--no-save` | `false` | Disable file writes; benchmark JSON goes to stdout |
| `--build` | `false` | Configure and compile before running |
| `--benchmark` | `false` | Run the timed pipeline instead of single-image inference |
| `--json` | `null` | Benchmark JSON path; stdout when absent or with `--no-save` |
| `--pipeline-streams` | `1` | Independent streams per round: 1 or 2 |
| `--warmup` | `20` | Warmup frames per stream per round (0 or more) |
| `--runs` | `200` | Measured frames per stream per round (1 or more) |
| `--rounds` | `3` | Measured rounds (1 or more) |
| `--opencv-threads` | `all` | OpenCV thread count or `all` online CPUs |
| `--resize-type` | `0` | Resize mode; only 0 (448×448 direct stretch) is accepted |
| `--runtime-source-sha256` | `null` | Caller-supplied 64-hex digest recorded in benchmark JSON |
| `--executable-sha256` | `null` | Caller-supplied 64-hex digest recorded in benchmark JSON |

Defaults are `auto`, `n` and `test_data/person.jpg`. Benchmark defaults are one stream, 20 warmups, 200 runs per stream and three rounds. `--no-save` directs single-image output to stdout only and benchmark JSON to stdout without writing files. Optional digest flags require 64 hexadecimal digits and are recorded verbatim; they do not trigger digest verification by the binary.

<a id="interface-lifecycle"></a>
## API, stages and resource lifetime

Each `yolo::Yolo26ReID` instance owns the packed model, input tensors and output tensor; the destructor releases owned tensors before unloading the model. Instances are synchronous and must not be shared across threads; use one independent instance per stream. `preprocess(const cv::Mat &)` requires `CV_8UC3`, stretches to 448×448, converts BGR to NV12 and returns `Prepared` with owned Y and interleaved UV planes. `infer(const Prepared &)` uploads the planes, submits one synchronous task, copies the raw output bytes and returns `RawResult` with an `OutputPlan` (`F32`, `I8`, `U8`, `I16` or `I32`, byte stride, required span and `SCALE` factors). `postprocess(const RawResult &)` and `normalized_embedding(...)` validate the 512-element span, dequantize integers and normalize in double precision to produce an owned `std::vector<double>` unit vector. `predict(const cv::Mat &)` chains all three stages. `yolo::parse` and `yolo::execute` live in `cli.hpp`; `Nv12Input`, `PackedModelOwner`, `OutputTensorOwner` and `InputPlan` live in `backend.hpp`. Invalid descriptors throw `std::invalid_argument`; SDK or runtime failures throw `std::runtime_error`; the CLI catches exceptions and returns exit code 2.

<a id="results-interpretation"></a>
## Results and verification limits

Single-image mode prints a JSON array of 512 doubles (17 significant digits, L2-normalized in double precision) to stdout and, unless `--no-save` is set, writes the same array to `embedding.json` or the `--output` path. Exit code 0 means success; argument, SDK, write and benchmark run or JSON write failures all exit with code 2. `--no-save` writes no files; an existing output path fails with exit code 2. Values are unit descriptors for cosine or squared-Euclidean comparison; there are no detection boxes or confidence scores.

In benchmark mode stderr prints per-round and aggregate stage statistics. The JSON (written to `--json FILE`, or stdout when no path is given or `--no-save` is set) records `model_sha256`, `schema_version: 1`, `model`, `image`, `implementation: "native_cpp_yolo26_reid"`, `output_kind: "embedding"`, `timing_scope: "in_memory_bgr_to_embedding"`, `pipeline_streams`, `runtime_submission_threads`, CPU/OpenCV thread metadata, optional caller digests, `resize_type: 0`, warmup/run/round counts, `timed_frames`, `aggregate_wall_ms`, `outputs_per_frame: 512`, per-stage `metrics_ms` statistics (mean, p50, p95, min, max for preprocess, runtime, postprocess and end_to_end) and `throughput_fps`. It contains no detection-score, confidence or NMS threshold fields. Timing covers in-memory BGR to normalized embedding and excludes image decode and file I/O.

All 40/40 target/variant combinations were validated on the real boards with the native executable: the 100-crop Python/C++ parity check passed with minimum cosine similarity at least 0.9999999999999994. The measured aggregate end-to-end throughput (in-memory BGR to normalized embedding) for 1 / 2 streams spans:

| Target | C++ E2E FPS, 1 stream | C++ E2E FPS, 2 streams |
|---|---:|---:|
| X5 | 25.00–156.00 | 26.65–252.66 |
| S100 | 187.22–651.25 | 243.56–994.01 |
| S100P | 253.33–824.22 | 337.77–1269.32 |
| S600 | 327.28–897.05 | 638.48–1528.73 |

Board accuracy, parity and runtime throughput for all 40 combinations are recorded in the sample [expected results](../../README.md#expected-results).
