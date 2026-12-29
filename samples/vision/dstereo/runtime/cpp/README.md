English | [简体中文](README_cn.md)

# DStereo C++ Runtime

<a id="overview"></a>
## C++ Inference Overview

This directory provides the native C++ runtime for DStereo on RDK X5, S100, and S600 using the board DNN/UCP SDK. The main interface [`ds::DStereoEstimator`](inc/depth.hpp) exposes `preprocess → infer → postprocess → predict`.

<a id="directory"></a>
## Directory structure

```text
cpp/
├── CMakeLists.txt      # Explicit -DRDK_TARGET=x5|s100|s600 build (plus fake-SDK tests)
├── run.sh              # Runs build/dstereo with forwarded arguments
├── inc/
│   ├── cli.hpp         # Options struct and CLI parse/describe/save declarations
│   └── depth.hpp       # Spec, Result, Pair, Heads, and DStereoEstimator API
└── src/
    ├── backend.hpp     # Shared tensor metadata checks, allocation, and dequantization
    ├── backend_x5.cpp  # RDK X5 HB-DNN backend adapter
    ├── backend_s.cpp   # RDK S100/S600 DNN + UCP backend adapter
    ├── cli.cpp         # CLI parser, variants.json loader, NPY/PNG/JSON output
    ├── depth.cpp       # Calibration check, preprocess, 9-channel fusion, and predict
    └── main.cpp        # Command-line entry point
```

<a id="supported-boards"></a>
## Supported Boards

| Board | Support | Build Target & Dependencies |
| --- | --- | --- |
| RDK X5 | Supported (`v2.7`) | `-DRDK_TARGET=x5`, `libdnn` (`dnn/hb_dnn.h`, `dnn/hb_sys.h`), OpenCV |
| RDK S100 | Supported (`v2.4` / `v3.1`) | `-DRDK_TARGET=s100`, `libdnn` + `libhbucp` (`hobot/dnn/hb_dnn.h`, `hobot/hb_ucp.h`), OpenCV |
| RDK S600 | Supported (`v2.4` / `v3.1`) | `-DRDK_TARGET=s600`, `libdnn` + `libhbucp`, OpenCV |
| RDK S100P | Not supported | No published artifact for S100P |

<a id="dependencies"></a>
## Dependencies

- C++17 compiler and CMake ≥ 3.16.
- OpenCV development libraries (`core`, `imgproc`, `imgcodecs`).
- Matching board SDK (`dnn` on X5; `dnn` + `hbucp` on S100/S600).
- Shared repository utilities in `utils/c_utils/` (`platform_identity`, `sha256`, linked automatically by CMake).

<a id="build"></a>
## Build

Pass `-DRDK_TARGET` explicitly on the target board (or with a matching cross-toolchain):

```bash
# cwd: samples/vision/dstereo/runtime/cpp
cmake -S . -B build -DRDK_TARGET=s100   # x5 | s100 | s600
cmake --build build -j
# expect: build/dstereo executable
```

- At startup, the constructor verifies that the compiled `BOARD` macro matches the local board identity.
- Pass `-DDSTEREO_FAKE_SDK=ON` on a development host to compile only the offline fake-SDK unit tests.

<a id="run"></a>
## Run

Download the matching artifact per [model preparation](../../model/README.md), then run on board:

```bash
# cwd: samples/vision/dstereo/runtime/cpp/build
./dstereo --target s100 --variant v3.1 \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# expect: exit 0; results saved under dstereo-results/
```

Convenience launcher and inspection:

```bash
# Run from the repository root via run.sh
bash samples/vision/dstereo/runtime/cpp/run.sh --target s100 --variant v3.1

# List supported matrix or resolve model path without loading the graph
./dstereo --list-models
./dstereo --target s100 --variant v3.1 --dry-run
```

<a id="parameters"></a>
## Parameters

Options use space-separated tokens (`--option value`); `--option=value` is not accepted:

| Parameter | Default | Description |
| --- | --- | --- |
| `--target` | `auto` | Board: `auto`, `x5`, `s100`, or `s600` |
| `--variant` | `auto` | Graph version: `auto`, `v2.4`, `v2.7`, or `v3.1` (`auto`: `x5→v2.7`, `s100/s600→v3.1`) |
| `--model` | `samples/vision/dstereo/model/<filename>` | Compiled model path; suffix must match platform format |
| `--left` | `samples/vision/dstereo/test_data/left.png` | Rectified left uint8 BGR frame |
| `--right` | `samples/vision/dstereo/test_data/right.png` | Matching rectified right frame |
| `--output-dir` | `dstereo-results` | Output directory (created if needed) |
| `--fx` | `null` | Focal length in source pixels (positive; pair with `--baseline`) |
| `--baseline` | `null` | Stereo baseline in metres (positive; pair with `--fx`) |
| `--vis-max-disp` | `null` | Positive disparity cap (pixels) for color preview |
| `--list-models` | `false` | Print the five supported rows and exit |
| `--dry-run` | `false` | Print resolved selection and exit without loading the graph |

<a id="interface-lifecycle"></a>
## Interface & Resource Lifecycle

- **Configuration**: `ds::Options` ([`inc/cli.hpp`](inc/cli.hpp)) stores CLI flags and paths; `ds::Spec` ([`inc/depth.hpp`](inc/depth.hpp)) stores target, variant, and graph dimensions.
- **RAII ownership**: `ds::DStereoEstimator` validates board identity and tensor metadata on construction and allocates reusable buffers; the destructor releases all tensors and model handles (non-copyable).
- **Concurrency**: calls on one instance must be serialized by the caller; use one instance per worker thread. Static `postprocess()` is stateless.

Pipeline stages:

| Method | Behavior |
| --- | --- |
| `preprocess(left, right) -> Pair` | Validates matching `CV_8UC3` frames, resizes with `INTER_LINEAR` to `Spec::input`, and stores source geometry |
| `infer(pair) -> Heads` | Encodes NV12 inputs, executes BPU inference, and dequantizes outputs via `(raw - zero) * scale` into owned `CV_32F` heads |
| `postprocess(heads, original, fx, baseline) -> Result` | Runs 9-channel convex upsampling (`v2.4`/`v2.7`) or direct `disp_pred` (`v3.1`), clamps negatives to zero, scales to source size, and computes optional depth |
| `predict(left, right, fx, baseline) -> Result` | Validates calibration and composes `preprocess → infer → postprocess` |

<a id="results-interpretation"></a>
## Interpreting Results

Normal inference exits `0` silently on stdout; errors print to stderr and exit `1`. Output files under `--output-dir`:

| File | Format and meaning |
| --- | --- |
| `disparity.npy` | NumPy `'<f4'` `(H, W)` source-pixel disparity; invalid/negative pixels set to `0` |
| `disparity_color.png` | Turbo colormap preview; disparity `<= 0` rendered black |
| `depth_m.npy` | Optional float32 `(H, W)` metric depth (`fx * baseline / disparity`) |
| `depth_mm.png` | Optional uint16 depth in millimetres, clipped to `65535` mm (65.535 m) |
| `report.json` | Target, variant, model SHA-256, L2M environment value, and calibration metadata |

See [`evaluator/README.md`](../../evaluator/README.md#reference-results) for full multi-board C++ latency benchmarks and Python parity numbers.
