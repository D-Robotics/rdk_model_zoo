English | [简体中文](README_cn.md)

# Native OSNet verification

<a id="overview"></a>
## Overview

Verify decoded RGB crops and raw features against a fixed fixture. Measure preprocessing, synchronous inference and L2 normalization with one or two streams.

<a id="directory"></a>
## Directory

- `inc/matching.hpp` and `src/matching.cpp` define the SDK-free model API and its private implementation.
- `inc/cli.hpp`, `src/cli.cpp` and `src/main.cpp` handle options, fixtures, verification and timing reports.
- `run.sh` validates the board and model SHA-256, then uses `CMakeLists.txt` to build in `build/<target>/`.

<a id="supported-boards"></a>
## Supported boards

Use [model preparation](../../model/README.md) to obtain the X5 RGB BIN or the matching S100/S100P/S600 F32-input HBM. For X5, import a private bundle with `--fixtures`. For S-series, prepare [matching references](../../evaluator/S_SERIES.md) using the same HBM with the Python SDK.

Each fixture directory needs `images.dat` (decoded RGB crops plus signed Pillow reference planes) and `<variant>.f32` (512 raw float32 values per crop in the same order).

<a id="dependencies"></a>
## Dependencies

- CMake ≥3.16, AArch64 C++17 compiler with NEON, pthreads and Python 3 for launcher checks.
- X5 uses `dnn/hb_dnn.h`, libdnn 1.24.5 and HBRT 3.15.55.0.
- S-series uses `hobot/dnn/hb_dnn.h`, `hobot/hb_ucp.h`, libdnn/libhbucp 3.13.6 and HBRT 4.7.5.

<a id="build"></a>
## Build

For a manual X5 build, run from the repository root. The launcher also performs this step.

```bash
cpp=samples/vision/osnet/runtime/cpp
cmake -S "$cpp" -B "$cpp/build/x5" -DRDK_TARGET=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build "$cpp/build/x5" --parallel
```

Specify `RDK_TARGET` as `x5`, `s100`, `s100p` or `s600` and use a separate build directory per target. S-series builds define `OSNET_UCP`. Override `RDK_INCLUDE_DIR` and `RDK_LIBRARY_DIR` for SDKs outside `/usr/hobot/include` and `/usr/hobot/lib`.

To check the API and CLI on a host with a synthetic SDK, run the following commands from the repository root with Python 3, NumPy and Pillow ≥9.1.

```bash
cpp=samples/vision/osnet/runtime/cpp
cmake -S "$cpp" -B "$cpp/build/host-x5" -DRDK_TARGET=x5 -DOSNET_HOST_TESTS=ON
cmake --build "$cpp/build/host-x5" --parallel
(cd "$cpp/build/host-x5" && ctest --output-on-failure)
```

<a id="run"></a>
## Run

Run from the repository root after preparing the model and fixtures. Choose one of the following examples.

```bash
bash samples/vision/osnet/runtime/cpp/run.sh
VARIANT=spatial-rgb-int16 RUNS=3000 OUTPUT_JSON=/tmp/osnet-int16.json \
  bash samples/vision/osnet/runtime/cpp/run.sh
TARGET=s100 VARIANT=s100-f32-int16 FIXTURE_DIR=/data/osnet/s100 \
  bash samples/vision/osnet/runtime/cpp/run.sh
```

For per-frame benchmarks, choose a writable output directory.

```bash
BENCHMARK=1 STREAMS=1 WARMUP=20 RUNS=200 ROUNDS=3 OUTPUT_JSON=/absolute/new/e2e-1.json bash samples/vision/osnet/runtime/cpp/run.sh
BENCHMARK=1 STREAMS=2 WARMUP=20 RUNS=200 ROUNDS=3 OUTPUT_JSON=/absolute/new/e2e-2.json bash samples/vision/osnet/runtime/cpp/run.sh
```

<a id="parameters"></a>
## Parameters

The launcher reads environment variables. Relative overrides resolve from the calling directory.

| Variable | Default | Use |
| --- | --- | --- |
| TARGET | x5 | x5 / s100 / s100p / s600 |
| VARIANT | spatial-rgb-late8 | Use `<target>-f32-int16` for S-series |
| MODEL_PATH | `model/<filename>` | Registered BIN/HBM |
| FIXTURE_DIR | `test_data/fixture` | Crops and references |
| BUILD_DIR | `runtime/cpp/build` | Parent of target directories |
| OUTPUT_JSON | `<BUILD_DIR>/<TARGET>/result.json` | Timing report |
| BENCHMARK | 0 | 1 enables per-frame timing |
| STREAMS | 1 | 1 or 2 benchmark workers |
| WARMUP | 20 | Warmups per worker per benchmark round |
| RUNS | 3000 / 200 | Standard / benchmark frames per stream per round |
| ROUNDS | 3 | Benchmark rounds |
| PYTHON_BIN | python3 | Launcher checks |
| CXX | CMake | Compiler selected at first configuration |

Direct calls use positional arguments and skip launcher identity checks. `RUNS` defaults to 1000 in the first form.

```bash
osnet MODEL images.dat reference.f32 result.json [RUNS]
osnet --benchmark MODEL images.dat reference.f32 result.json STREAMS WARMUP RUNS ROUNDS
```

<a id="interface-lifecycle"></a>
## Interface and lifecycle

Construct `osnet::OSNet` with an `OSNetConfig` as shown in [main.cpp](src/main.cpp). Each instance owns a model, resize cache and SDK buffers until destruction. Use one instance per worker. Each stage returns independent storage.

1. `preprocess` resizes an RGB `Crop` to 128×256. `PreparedInput` holds signed planar RGB and, for S-series, normalized F32 NCHW input.
2. `infer` uploads the tensor, cleans the cache, waits for the task, releases it, invalidates output cache and copies 512 raw floats.
3. `postprocess` applies L2 normalization. `predict` combines the three stages.

<a id="results-interpretation"></a>
## Results

Each worker checks every fixture before timing. A mismatch produces a nonzero exit code. On success, `result.json` contains the following measurements.

- Standard mode reports `preprocess_exact`, `feature_max_abs_error`, `l2_norm_max_error` and milliseconds for `native_forward`, `pipeline` and `preprocess` (mean, median, p95, p99, min, max). Native and pipeline timing each use 50 warmups.
- Benchmark mode reports per-frame stage times, round wall times and aggregate FPS from the common wall interval. Three rounds of 200 frames per stream give 600 or 1,200 timed frames. Decode, file I/O and retrieval are outside timing.

See [reference results](../../evaluator/README.md#reference-results).
