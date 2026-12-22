English | [简体中文](README_cn.md)

# C++ Runtime — DStereo

<a id="overview"></a>
## C++ inference

Run DStereo from a rectified stereo pair on RDK X5, S100 and S600 with the native DNN/UCP SDK. [`DStereoEstimator`](inc/depth.hpp) loads one graph for the selected target/variant, validates the board and tensor metadata, and exposes `preprocess`, `infer`, `postprocess` and `predict`. On S600 with `v3.1`, the tested runtime leaves `HB_DNN_USER_DEFINED_L2M_SIZES` untouched and runs normally with the variable unset; no manual L2M configuration is required, and `report.json` records the captured environment value.

<a id="directory"></a>
## Directory structure

```text
cpp/
├── CMakeLists.txt  # Explicit-target build (x5/s100/s600); optional fake-SDK host tests
├── run.sh  # Runs build/dstereo with forwarded arguments
├── inc/
│   ├── cli.hpp  # Options, parse, describe and save declarations
│   └── depth.hpp  # Spec, Result, Pair, Heads and DStereoEstimator API
└── src/
    ├── backend.hpp  # Shared tensor validation, allocation and decoding helpers
    ├── backend_s.cpp  # S100/S600 DNN + UCP backend
    ├── backend_x5.cpp  # X5 HB-DNN backend
    ├── cli.cpp  # Argument parsing, variants.json loading, previews and report
    ├── depth.cpp  # Calibration validation, preprocess, postprocess and predict
    └── main.cpp  # Entry point: parse, describe or run, save
```

<a id="supported-boards"></a>
## Supported Boards

| Board | C++ entry | Requirements |
| --- | --- | --- |
| X5 | available | `DStereoV2.7_int16.bin` (`v2.7`), X5 system `libdnn` (`dnn/hb_dnn.h`, `dnn/hb_sys.h`; tested hobot-dnn 3.0.4 / DNN Runtime 1.24.5), OpenCV development libraries, `-DRDK_TARGET=x5` |
| S100 | available | `S100_DStereoV2.4_416x640.hbm` (`v2.4`) or `S100_DStereoV3.1.0_320x576_mix.hbm` (`v3.1`), S100 DNN/UCP SDK (`hobot/dnn/hb_dnn.h`, `hobot/hb_ucp.h`, `libdnn` + `libhbucp`; tested hobot-dnn 4.0.5 / DNN Runtime 3.13.6), OpenCV, `-DRDK_TARGET=s100` |
| S600 | available | `S600_DStereoV2.4_640x416.hbm` (`v2.4`) or `S600_DStereoV3.1.0_352x640.hbm` (`v3.1`), S600 DNN/UCP SDK (tested hobot-dnn 5.1.0 / DNN Runtime 3.13.6), OpenCV, `-DRDK_TARGET=s600` |
| S100P | — | not supported; rejected by the runtime and downloader |

`--variant auto` (the default) maps `x5` to `v2.7` and `s100`/`s600` to `v3.1`. A target/variant pair outside the five rows above (`x5 + v2.4`, `x5 + v3.1`, `s100/s600 + v2.7`, `v3.2`) is rejected during option parsing. Prepare the matching artifact per [model preparation](../../model/README.md).

<a id="dependencies"></a>
## Dependencies

- Toolchain: a C++17 compiler (the board GCC of the matching RDK OS image or an OE cross compiler for that image).
- CMake ≥ 3.16.
- OpenCV development libraries providing `core`, `imgproc` and `imgcodecs` (`find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)`).
- Board SDK: X5 links `dnn` and includes `dnn/hb_dnn.h` / `dnn/hb_sys.h`; S100 and S600 link `dnn` and `hbucp` and include `hobot/dnn/hb_dnn.h` / `hobot/hb_ucp.h`.
- The build automatically includes the repository's shared `utils/c_utils` helpers (`platform_identity.h`, `sha256.h` and `platform_identity.cc` for production builds).

<a id="build"></a>
## Build

The target is selected explicitly with `-DRDK_TARGET=x5|s100|s600`; CMake fails if the variable is missing or invalid. This sample does not auto-detect the SoC at configure time. Run the build commands on the matching board (or with the matching cross compiler):

```bash
# cwd: samples/vision/dstereo/runtime/cpp (RDK X5)
cmake -S . -B build -DRDK_TARGET=x5
cmake --build build -j
# expect: build/dstereo linked against the X5 libdnn and OpenCV

# cwd: samples/vision/dstereo/runtime/cpp (RDK S100)
cmake -S . -B build -DRDK_TARGET=s100
cmake --build build -j
# expect: build/dstereo linked against libdnn + libhbucp and OpenCV

# cwd: samples/vision/dstereo/runtime/cpp (RDK S600)
cmake -S . -B build -DRDK_TARGET=s600
cmake --build build -j
# expect: build/dstereo linked against libdnn + libhbucp and OpenCV
```

The production constructor validates that the compiled `BOARD` macro matches the local board identity read from the system identity files (`rdk::identify_target(rdk::read_native_identity())`) and exits with `Local or build target mismatch` otherwise; run a binary built for the same target as the board. Add `-DDSTEREO_FAKE_SDK=ON` only for host tests: it builds `test_cli`, `test_native_contract`, `test_native_io` and `test_resources` against the SDK doubles under `tests/fake_sdk/` and does not link the vendor SDK or produce a production board executable. `run.sh` executes `build/dstereo` with forwarded arguments.

<a id="run"></a>
## Run

Prepare the artifact first (see [model preparation](../../model/README.md)), then run from the build directory on the matching board:

```bash
# cwd: samples/vision/dstereo/runtime/cpp/build (RDK X5; auto -> x5 + v2.7)
./dstereo --fx 507.53142614849384 --baseline 0.06554171017544054
# expect: exit 0; disparity.npy, disparity_color.png, depth_m.npy,
# depth_mm.png and report.json in dstereo-results/

# cwd: samples/vision/dstereo/runtime/cpp/build (RDK S100; auto -> s100 + v3.1)
./dstereo --target s100 --variant v3.1 \
  --fx 507.53142614849384 --baseline 0.06554171017544054

# cwd: samples/vision/dstereo/runtime/cpp/build (RDK S600; auto -> s600 + v3.1)
./dstereo --target s600 --variant v3.1 \
  --fx 507.53142614849384 --baseline 0.06554171017544054
```

A customized run with explicit paths and calibration values:

```bash
# cwd: samples/vision/dstereo/runtime/cpp/build
./dstereo --target s100 --variant v3.1 \
  --model ../../../model/S100_DStereoV3.1.0_320x576_mix.hbm \
  --left ../../../test_data/left.png \
  --right ../../../test_data/right.png \
  --output-dir dstereo-results \
  --fx 507.53142614849384 --baseline 0.06554171017544054
# expect: exit 0; adds depth_m.npy and depth_mm.png
```

Default left/right images and the resolved model path use the compile-time `SAMPLE` directory (`samples/vision/dstereo`). Relative paths on the command line resolve against the current working directory. From the repository root, `bash samples/vision/dstereo/runtime/cpp/run.sh --target s100 --variant v3.1 --fx 507.53142614849384 --baseline 0.06554171017544054` runs the same binary with repo-root-relative defaults. Without `--fx` and `--baseline`, only disparity files and the report are written.

List or dry-run without loading the graph:

```bash
# cwd: samples/vision/dstereo/runtime/cpp/build
./dstereo --list-models
./dstereo --target s100 --variant v3.1 --dry-run
# expect: five "target variant filename" lines, or one "target variant model" line
```

`./dstereo --help` (or `-h`) prints the usage line and exits `0`.

<a id="parameters"></a>
## Parameters

Options use separate tokens (`--option value`); `--option=value` is not accepted. Flags take no value.

| Parameter | Default | Description |
| --- | --- | --- |
| `--target` | `auto` | Board: `auto`, `x5`, `s100` or `s600`; `auto` resolves from local board identity at runtime |
| `--variant` | `auto` | Graph version: `auto`, `v2.4`, `v2.7` or `v3.1`; `auto` maps `x5` to `v2.7` and `s100`/`s600` to `v3.1` |
| `--model` | resolved to `samples/vision/dstereo/model/<selected filename>` | Compiled BIN or HBM; suffix must match the matrix format (`.bin` for X5, `.hbm` for S100/S600) |
| `--left` | `samples/vision/dstereo/test_data/left.png` | Rectified left frame (uint8 BGR) |
| `--right` | `samples/vision/dstereo/test_data/right.png` | Matching rectified right frame |
| `--output-dir` | `dstereo-results` | Output directory, created if needed |
| `--fx` | `null` | Focal length in original pixels (positive); required together with `--baseline` |
| `--baseline` | `null` | Baseline in metres (positive); required together with `--fx` |
| `--vis-max-disp` | `null` | Positive maximum disparity (source pixels) for preview color scaling |
| `--list-models` | `false` | Print all five matrix rows and exit |
| `--dry-run` | `false` | Print resolved selection and exit without loading the graph |

`--fx`/`--baseline` must be finite and positive and supplied together; non-positive or non-finite numeric values, unsupported target/variant pairs and unknown options fail.

<a id="interface-lifecycle"></a>
## Interface & Resource Lifecycle

- Config: `ds::Options` in [`inc/cli.hpp`](inc/cli.hpp) holds `Spec spec`, `std::string model`, `left`, `right`, `dir`, `Number fx`, `baseline`, `maximum`, and `bool list`, `dry`. `ds::Spec` in [`inc/depth.hpp`](inc/depth.hpp) holds `target`, `variant`, `filename`, `cv::Size input` and `output`.
- Model: `ds::DStereoEstimator` owns one validated graph. The constructor checks `spec.target` against the compiled `BOARD` macro and local identity (`rdk::identify_target(rdk::read_native_identity())`), checks the model suffix (`.bin` for X5, `.hbm` for S100/S600) and supported variant combination, opens the graph, validates all tensor metadata and allocates tensors. It does not set or mutate `HB_DNN_USER_DEFINED_L2M_SIZES`. The destructor releases every allocated input/output tensor and the packed model handle. The estimator is non-copyable (`std::unique_ptr<Impl>`).
- Data flow: `preprocess(const cv::Mat&, const cv::Mat&) -> Pair` validates matching nonempty `CV_8UC3` uint8 BGR frames, resizes them with `INTER_LINEAR` to the matrix `input_size` and records the original size. `infer(const Pair&) -> Heads` encodes both views to NV12 uint8 planes and validates the graph tensor metadata: X5 `v2.7` (`640×352`) uses two packed per-view inputs `infra1`/`infra2`; S100/S600 `v2.4` (`640×416`) uses four split Y/UV inputs `infra1_y`/`infra1_uv`/`infra2_y`/`infra2_uv`; S100/S600 `v3.1` (S100 `504×280`, S600 `560×308`) uses four split Y/UV inputs `img1_y`/`img1_uv`/`img2_y`/`img2_uv`. It dequantizes SCALE outputs with `(raw - zero) * scale` and returns owned float32 heads in semantic order: X5 `v2.7` outputs `disp [1,9,88,160]` (int32, per-channel SCALE) and `spx [1,9,352,640]` (int16, SCALE); S100/S600 `v2.4` outputs `disp [1,9,104,160]` and `spx [1,9,416,640]` (both float32, with S100 `initdisp`/`initspx` auxiliary outputs safely ignored); S100/S600 `v3.1` outputs the single float32 `disp_pred` (S100 `[1,320,576]`, S600 `[1,352,640]`). `postprocess(const Heads&, cv::Size, Number fx, Number baseline) -> Result` is static and SDK-free, fuses the nine candidates with full-resolution weights by nine-channel weighted convex upsampling for `v2.4`/`v2.7` or uses the single `disp_pred` plane for `v3.1`, clamps negative disparity to zero, restores source resolution (`INTER_LINEAR` resize with `original.width / plane.cols` disparity scaling) and computes optional depth. `predict` composes them. `Result` holds CV_32F `cv::Mat disparity` in source pixels and optional CV_32F `cv::Mat depth` in metres. `ds::validate(fx, baseline)` enforces the calibration contract.
- Threading: no internal synchronization is provided; calls on one estimator are serialized by the caller. Use separate estimator instances for concurrent workers. `postprocess` is stateless.

<a id="results-interpretation"></a>
## Interpreting Results

`--list-models` prints one line per matrix row: `target variant filename`. `--dry-run` prints `target variant resolved_model_path`. A normal inference run prints nothing on success and exits `0`; errors print to stderr and exit `1`.

Per-variant graph input/output tensor names, shapes, dtypes and quantization handling are described under [Interface & Resource Lifecycle](#interface-lifecycle).

Outputs under `--output-dir`:

| File | Format and meaning |
| --- | --- |
| `disparity.npy` | NumPy `'<f4'` `(H, W)` float32 source-pixel disparity; invalid or negative pixels are `0` |
| `disparity_color.png` | Turbo colormap BGR preview; disparity `<= 0` is black; scale limited by `--vis-max-disp` or the frame maximum |
| `depth_m.npy` | Optional float32 `(H, W)` depth in metres when `--fx` and `--baseline` are supplied |
| `depth_mm.png` | Optional uint16 depth in millimetres, clipped to `0..65535` |
| `report.json` | OpenCV `FileStorage` JSON with `target`, `variant`, model `sha256`, the captured `HB_DNN_USER_DEFINED_L2M_SIZES` value, and `fx`/`baseline` when supplied |

Disparity and depth use the original rectified frame dimensions. Depth is `fx * baseline / disparity` where disparity is positive and `0` elsewhere; very small positive disparities produce a long tail of large depths in `depth_m.npy`, while `depth_mm.png` clips at 65.535 m (`65535` mm). The runtime does not measure latency or accuracy.

Measured C++ median latencies on the three recorded board environments (fixed 1280×720 test pair, 3 warm-up calls + median of 11 `predict()` calls, CPU governor `performance`) were: RDK X5 `v2.7` 114.71 ms (8.72 FPS); RDK S100 `v2.4` 28.80 ms (34.72 FPS) and `v3.1` 96.34 ms (10.38 FPS); RDK S600 `v2.4` 17.53 ms (57.05 FPS) and `v3.1` 68.03 ms (14.70 FPS). The complete environment, Python/HRT comparison and measurement conditions are in the [sample results table](../../README.md#expected-results). On S600 `v3.1`, this binary was also verified with `HB_DNN_USER_DEFINED_L2M_SIZES` cleared.
