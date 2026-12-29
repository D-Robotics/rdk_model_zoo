English | [简体中文](README_cn.md)

# YOLO26 ReID · C++17

<a id="overview"></a>
## C++ inference

Extract a 512-element unit vector from one BGR person crop, or measure throughput with one or two independent streams.

<a id="directory"></a>
## Directory structure

```text
cpp/
├── inc/            # reid.hpp, cli.hpp, backend.hpp
├── src/            # main.cpp, reid.cpp, cli.cpp, backend.cpp
├── CMakeLists.txt  # Target and SDK selection
├── launcher.py     # Resolve the model and executable
└── run.sh          # Launch the Python wrapper
```

<a id="supported-boards"></a>
## Supported boards

Each board supports [all ten variants](../../model/README.md#artifacts). Use a separate build directory for each target.

| Target | Model | SDK | Build directory |
| --- | --- | --- | --- |
| `x5` | `bayese` · `.bin` | DNN / hbSys | `build/x5` |
| `s100` | `nashe` · `.hbm` | DNN / UCP | `build/s100` |
| `s100p` | `nashm` · `.hbm` | DNN / UCP | `build/s100p` |
| `s600` | `nashp` · `.hbm` | DNN / UCP | `build/s600` |

<a id="dependencies"></a>
## Dependencies

- CMake 3.16+, C++17, OpenCV 4.x, Python 3.10+ for the launcher, `pthread`, `rt` and `dl`.
- **X5** `RDK_EXPECT_X5` selects `dnn/hb_sys.h` under `/usr/include` and `libdnn` under `/usr/lib`.
- **S series** `RDK_EXPECT_UCP` requires `hb_ucp_sys.h`. Headers come from `/usr/include/hobot`, `/usr/include/hobot/dnn` and `/usr/hobot/include`, libraries `libdnn` and `libhbucp` from `/usr/hobot/lib`.

<a id="build"></a>
## Build

On X5, start in `samples/vision/yolo26_reid/runtime/cpp`.

```bash
bash ../../model/download.sh --target x5 --variant n
cmake -S . -B build/x5 -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build build/x5 -j2
```

On the board, `RDK_TARGET=auto` calls `resolve_target()`. For cross builds, set an explicit target and matching sysroot. Use `RDK_SDK_INCLUDES` and `RDK_SDK_LIB_DIR` to point CMake at a single SDK.

<a id="run"></a>
## Run

Stay in the same directory. The default command writes `embedding.json`. Choose a new filename for each run.

```bash
bash run.sh
bash run.sh --target x5 --dry-run
bash run.sh --target x5 --variant n --output person.json
bash run.sh --target x5 --variant n --no-save
bash run.sh --target x5 --variant n --benchmark --pipeline-streams 2 \
  --warmup 20 --runs 200 --rounds 3 --json timing.json
```

`run.sh` reuses `build/<target>/yolo26_reid` unless you add `--build`. To run the executable directly, supply both `--model-path FILE` and `--test-img FILE` as separate flag/value pairs. The launcher also accepts `--key=value`.

<a id="parameters"></a>
## Parameters

The table shows effective defaults after the launcher and native parser run. Use `--output` for one image and `--json` with `--benchmark`.

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `--target` | str | `auto` | Choose auto, x5, s100, s100p or s600 |
| `--variant` | str | `n` | Choose n, s, m, l, x or append `-market` to any size |
| `--model-path` | Path | `null` | Local artifact override |
| `--test-img` | Path | `samples/vision/yolo26_reid/test_data/person.jpg` | Input BGR person crop |
| `--output` | Path | `embedding.json` | Single-image JSON output path ending in `.json` |
| `--list-models` | flag | `false` | Print release URLs, hashes, sizes and paths and exit |
| `--dry-run` | flag | `false` | Resolve and print the command without execution |
| `--no-save` | flag | `false` | Print results or benchmark JSON to stdout only |
| `--build` | flag | `false` | Configure and compile before running |
| `--benchmark` | flag | `false` | Run the timed pipeline instead of single-image inference |
| `--json` | Path | `null` | Benchmark report path (defaults to stdout) |
| `--pipeline-streams` | int | `1` | Independent streams per round (1 or 2) |
| `--warmup` | int | `20` | Warmup frames per stream per round (0 or more) |
| `--runs` | int | `200` | Measured frames per stream per round (1 or more) |
| `--rounds` | int | `3` | Measured rounds (1 or more) |
| `--opencv-threads` | int / all | `all` | OpenCV thread count or `all` online CPUs |
| `--resize-type` | int | `0` | Direct 448×448 stretch (only mode 0) |
| `--runtime-source-sha256` | str | `null` | Caller-supplied 64-hex digest recorded in benchmark JSON |
| `--executable-sha256` | str | `null` | Caller-supplied 64-hex digest recorded in benchmark JSON |

<a id="interface-lifecycle"></a>
## API and lifetime

Create one [`yolo::Yolo26ReID`](inc/reid.hpp) per stream and call it serially. Construction loads the model and allocates reusable tensors. Destruction frees the tensors before unloading the model.

```cpp
const std::string model_path =
    "../../model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin";
const auto image = cv::imread("../../test_data/person.jpg");
yolo::Yolo26ReID model(model_path);
const std::vector<double> embedding = model.predict(image);
```

| Stage | Operation |
| --- | --- |
| `preprocess` | Stretch a `CV_8UC3` BGR crop to 448×448 and return `Prepared` with owned Y and interleaved UV bytes. |
| `infer` | Upload NV12, wait for the BPU and copy the bytes and `OutputPlan` into `RawResult`. |
| `postprocess` | `normalized_embedding` reads 512 values by byte stride, dequantizes integers and returns an L2-normalized `std::vector<double>`. |

`predict` runs all three stages. Invalid tensors raise `std::invalid_argument` and SDK errors raise `std::runtime_error`.

<a id="results-interpretation"></a>
## Results

The native executable exits with code 0 on success or 2 on error. Single-image mode prints a JSON array of 512 doubles with up to 17 significant digits and saves the same array unless `--no-save` is set.

Benchmark mode prints round and aggregate statistics to stderr. The JSON goes to `--json` or stdout.

- `metrics_ms` gives mean, p50, p95, min and max for preprocessing, runtime, postprocessing and the full pipeline.
- `throughput_fps` is `timed_frames × 1000 / aggregate_wall_ms`. Timing covers decoded BGR to normalized embedding, excluding file I/O.
- `model_sha256` comes from the model file. Optional source and executable digests are recorded as supplied. See [board results](../../evaluator/README.md#reference-results).
