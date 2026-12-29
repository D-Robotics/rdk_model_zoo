English | [简体中文](README_cn.md)

# YOLOE C++ runtime

<a id="overview"></a>
## C++ inference

Use `run.sh` for single-image detection and segmentation or embed `Detector` in an application. The launcher selects the model, checks the board and files, and saves logs and masks. Use `--no-save` for a count only.

<a id="directory"></a>
## Directory structure

```text
cpp/
├── tests/  # Host unit tests
├── inc/  # Model and CLI headers: detect.hpp, cli.hpp
├── src/
│   ├── main.cpp  # Single-image prediction entry
│   ├── cli.cpp  # Arguments, rendering and stream timing
│   ├── detect.cpp  # Model stages and decoding
│   ├── backend.cpp  # Device memory and synchronous inference
│   ├── backend.hpp  # Private SDK interface
│   ├── tensor_ops.hpp  # NV12, DFL and tensor strides
│   └── benchmark.hpp  # Stream synchronization, statistics and reporting
├── CMakeLists.txt  # Build configuration
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── launcher.py  # Python script
└── run.sh  # Run the sample
```

<a id="supported-boards"></a>
## Supported boards

| Target | Variants / default | Model requirement | Support |
| --- | --- | --- | --- |
| X5 | v8s/m/l, 11s/m/l, 26n/s/m/l/x, default 11s | Locally converted floating-output model meeting the NHWC output contract, with explicit SHA-256 | supported |
| S100 | v8s/m/l, 11s/m/l, 26n/s/m/l/x, default 11s | Published 26 series or locally converted float HBM with explicit SHA-256 | supported |
| S100P | v8s/m/l, 11s/m/l, 26n/s/m/l/x, default 26n | Published 26 series or locally converted float HBM with explicit SHA-256 | supported |
| S600 | v8s/m/l, 11s/m/l, 26n/s/m/l/x, explicit variant | Local float HBM with SHA-256 | local only |

- For catalog S100/S100P YOLOE-26 PF HBMs, the launcher checks the catalog SHA-256.
- For original X5 and S100 11s/m/l releases, see the [Python guide](../python/README.md).
- Local conversions use ten FLOAT32 NHWC heads, with an X5 INT16 option detailed below.

For the [X5 build with ten FLOAT32 heads](../../model/README.md#converted-x5-11s-2026-11-02), select `--target x5 --variant 11s-native-20261102`. It uses full-range NV12, as do local X5 v8s/m/l and E26 models. Original 11s/m/l models use the I420 conversion.

<a id="dependencies"></a>
## Dependencies

Install a C++17 compiler, CMake 3.16+ and OpenCV C++ core/imgproc/imgcodecs development libraries. Set `OpenCV_DIR` to the installed OpenCV CMake package if discovery fails. Board inference also requires the matching DNN SDK and, for UCP headers, `libhbucp`.

<a id="build"></a>
## Select, build and run

Start in the repository root. The launcher needs Python 3.10+ and NumPy, with no Python OpenCV dependency. Set `PYTHON` to select the interpreter for `run.sh`.

If you start elsewhere, relative paths and default output resolve from your working directory. Subprocesses run from the repository root.

These host-safe commands inspect the active manifests and prepare a command without downloading, building, checking a board or executing inference:

```bash
bash samples/vision/yoloe/runtime/cpp/run.sh --list-models
bash samples/vision/yoloe/runtime/cpp/run.sh --target x5 --variant 11s --dry-run
bash samples/vision/yoloe/runtime/cpp/run.sh --target s100p --variant 26n --dry-run
```

A dry-run requires an explicit target. The preview shows the selected paths and native arguments. S11 integer outputs require a local float conversion.

- For the original X5 example, run `python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s`.
- For a local S model, follow the [conversion workflow](../../conversion/README.md). Substitute the actual FLOAT32 NHWC HBM path and its 64-digit hexadecimal SHA-256 below.

```sh
bash samples/vision/yoloe/runtime/cpp/run.sh --target s100p --variant 26n \
  --model-path /path/to/converted-float.hbm \
  --local-float-sha256 REPLACE_WITH_EXPECTED_64_HEX_SHA256 \
  --build --output outputs/yoloe_cpp_s100p_26n_run1
```

- `--build` checks inputs and builds `runtime/cpp/build/<target>/yoloe_demo` in Release mode on the matching board. Omit it to reuse the executable.
- For a separate build, replace `--build` with `--binary /absolute/path/yoloe_demo`. Use these commands to specify SDK paths.

For manual SDK or CLI builds, set `RDK_TARGET` to `x5`, `s100`, `s100p` or `s600` to match your board. The launcher passes the selected target automatically.

```sh
cmake -S samples/vision/yoloe/runtime/cpp -B /tmp/yoloe-board-cli \
  -DRDK_TARGET=s100p -DYOLOE_BUILD_CLI=ON -DCMAKE_BUILD_TYPE=Release \
  -DYOLOE_DNN_INCLUDE_DIR=/path/to/sdk/include \
  -DYOLOE_DNN_LIBRARY=/path/to/sdk/lib/libdnn.so
cmake --build /tmp/yoloe-board-cli --parallel 2
```

If CMake cannot find `libhbucp`, set `YOLOE_UCP_LIBRARY` to the matching UCP library. Run the example with `--binary /tmp/yoloe-board-cli/yoloe_demo`.

## Build the application library

From the repository root, build the core static library:

```bash
cmake -S samples/vision/yoloe/runtime/cpp -B /tmp/yoloe-stage-core
cmake --build /tmp/yoloe-stage-core --parallel 4
```

The output is `libyoloe_core.a`. Add this directory with CMake `add_subdirectory` and link `yoloe_core`; include paths and OpenCV dependencies propagate to the application. For board inference, use the `YOLOE_BUILD_SDK=ON` library build below or the `YOLOE_BUILD_CLI=ON` executable build above.

<a id="run"></a>
## Run

After [preparing the catalog model](../../model/README.md), build and run on S100P. From `samples/vision/yoloe/runtime/cpp`, the equivalent command is `bash run.sh --target s100p --variant 26n --build`.

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target s100p --variant 26n
bash samples/vision/yoloe/runtime/cpp/run.sh --target s100p --variant 26n --build
```

<a id="parameters"></a>
## Launcher parameters

| Option | Default / effect |
| --- | --- |
| `--target` | `auto`; detected local board for execution, explicit target required for dry-run |
| `--variant`, `--asset-id` | Target defaults above; an asset ID is the exact active manifest reference, conflicting choices fail |
| `--model-path` | Selected model's default path; override for an existing file |
| `--local-float-sha256` | Custom floating-output digest; requires `--model-path` |
| `--test-img` | Sample `test_data/office_desk.jpg`; decoded as BGR |
| `--no-save` | Skip the result directory, images, logs and reports during normal inference. |
| `--label-file` | Sample `test_data/classes.names`; fixed ordered 4585 labels, exact digest required |
| `--output` | `outputs/yoloe_cpp`; must be a new directory, never overwrites an earlier run |
| `--build`, `--binary` | Explicit build or separately built native executable; mutually exclusive |
| `--score-thres` | 0.25, strictly between 0 and 1 |
| `--nms-thres` | E11 only, default 0.7 in [0,1]; E26 rejects even an explicit default |
| `--resize-type` | 1 = letterbox; E11 also permits 0 = stretch; E26 requires 1 |
| `--max-det` | E26 only, 300 by default, range 1..8400; E11 accepts only the unchanged default |
| `--multi-label` | E26 only; default one class per selected anchor |
| `--no-morph` | Disable S E11 CLI's default 5×5 opening; X5 E11/E26 already disable morphology |
| `--no-contour` | Omit contour drawing; masks and detections are unchanged |
| `--list-models`, `--dry-run` | Read-only inspection modes; mutually exclusive |

The launcher supplies the native arguments. Use separate `--key value` tokens and run the binary with `--help` alone to inspect them.

- Provide `--target`, `--variant`, `--model-path`, `--model-sha256`, `--test-img` and `--label-file`. Add `--output` unless using `--no-save`.
- `--model-sha256` identifies the verified file bytes. The SDK uses default core and priority settings.

## Modules and model contract

| Module | Responsibility |
| --- | --- |
| `launcher.py`, `run.sh` | Publication selection, explicit build, process logs and run records |
| `src/main.cpp` | CLI orchestration: preflight gate → inputs → `Detector` built from model/config/gate → `predict` → saved results |
| `src/cli.cpp`, `inc/cli.hpp` | Strict option parsing, image/label byte-exact loading, fresh-output policy and report/mask writing |
| `src/detect.cpp`, `inc/detect.hpp` | The whole YOLOE model in one unit: geometry, NV12 preparation, `bind_heads` role binding, E11/E26 decodes, mask restoration, board/model/vocabulary preflight, the `preprocess`/`infer`/`postprocess`/`predict` stages and the board DNN adapter (compiled with `YOLOE_HAS_SDK`) |

The private helpers in `src/tensor_ops.hpp` check storage before decoding.

- `nhwc_float_plan` checks unquantized batch-one FLOAT32 NHWC, row and cell strides, and buffer capacity.
- `copy_float_output` removes padding and rejects nonfinite values.
- `bind_heads` uses unique shapes to bind all ten roles.

| Role | Shape at stride 8 / 16 / 32 |
| --- | --- |
| Class logits | `[1,80,80,4585]` / `[1,40,40,4585]` / `[1,20,20,4585]` |
| E11 DFL boxes | Same spatial shapes, 64 channels |
| E26 direct LTRB boxes | Same spatial shapes, 4 channels |
| Mask coefficients | Same spatial shapes, 32 channels |
| Prototype | One `[1,160,160,32]` tensor |

Choose E11 (64 box channels) or E26 (4). The adapter checks the family, vocabulary width and complete set of unique roles before allocation.

The private DNN backend (`src/backend.hpp` and `src/backend.cpp`) provides `PackedModelOwner`, `Nv12Input`, `BasicTaskOutputs` and synchronous execution. S100/S100P catalog E26 uses symmetric SCALE INT32 heads and INT8 prototypes with checked physical strides and scalar or per-channel scales.

## Candidate decoding

Both decoders check ten finite, compact float vectors and their lengths before use. Supply class logits, boxes and coefficients per stride, then the prototype. Scores use sigmoid and each box retains its coefficients.

| Policy | `decode_e11` (E11/v8) | `decode_e26` |
| --- | --- | --- |
| Regression | Four stabilized 16-bin DFL expectations | Four direct LTRB distances |
| Score threshold in `(0,1)` | ≥ 0.25 by default | > 0.25 by default |
| Selection | One class per anchor, classwise NMS, cap 300 | Global Top-K, default 300 in `1..8400`, no NMS |
| Ties | Stable scale/anchor order within class | Lower scale, anchor and class, then selected rank and class for multi-label |

E11 suppresses only IoU above the NMS threshold (default 0.7 in `[0,1]`). Results follow ascending class and descending score unless the cap requires global ranking.

E26 multi-label storage scales with selected anchors × 4585. Decoding rejects nonfinite boxes, including stride multiplication overflow.

### Restoring coordinates and masks

`prepare_bgr` owns a 640×640 BGR canvas and geometry. Linear letterbox keeps each dimension at least one pixel. Invert boxes using the actual horizontal and vertical scales.

- E11 truncates resized dimensions and pads with 127. Stretch uses nearest-neighbor.
- E26 requires letterbox with ties-to-even rounding and padding 114.

Each instance projects 32 coefficients onto the shared prototype. Invalid geometry, reversed boxes, incorrect prototype length, nonfinite values or overflow raise errors.

- **X5 DFL** — `restore_e11_masks` crops sigmoid probabilities using floating bounds at 160×160. Resize bilinearly to 640×640, remove padding and resize bilinearly to source size. Keep pixels `> 0.5` for `mask_layout=full`.
- **S11** — Clip to content and truncate prototype bounds. Threshold the raw projection at `> 0.5`, resize with Lanczos4 and optionally apply a rectangular 5×5 opening (`do_morph=false` in the library). Normalize nonzero pixels to 1.
- **E26** — `restore_e26_masks` interpolates logits to 640×640, thresholds at zero and crops to the model box. It removes padding and uses nearest-neighbor sampling for the integer-truncated source ROI.

Masks own their `CV_8UC1` pixels (`uint8 {0, 1}`). An ROI can have zero width or height.

<a id="interface-lifecycle"></a>
## Interface and lifetime

`yoloe::YOLOE` is an alias for `yoloe::Detector`. `Detector` owns a `std::unique_ptr<Runner>`. `Detector(SdkModel, Config, SdkPreflight)` creates the board adapter. Inject a matching runner for a custom backend or test.

Construction checks the configuration and protocol and releases the backend on failure. Each backend verifies hardware, model and SDK metadata, then returns ten independent compact FLOAT32 vectors in semantic order.

1. `preprocess` owns Y (409600 bytes), interleaved UV (204800 bytes) and the source geometry.
2. `infer` calls the runner once and returns owned outputs with that geometry.
3. `postprocess` aligns the box, score, label and mask in each `Instance`.

Use one model per thread. Keep prepared and raw batches with their originating model, even if another model uses the same protocol. Raw outputs and masks stay valid across predictions.

The application supplies the matching backend in this example.

```cpp
#include "detect.hpp"
yoloe::Result process_image(yoloe::Config config,
                            std::unique_ptr<yoloe::Runner> backend,
                            const cv::Mat& image) {
    yoloe::Detector task(config, std::move(backend));
    auto prepared = task.preprocess(image);
    auto raw = task.infer(prepared);
    return task.postprocess(raw);
    // task.predict(image) composes the same three operations.
}
```

Library defaults are E11, score 0.25, unset NMS (E11 uses 0.7), morphology off, letterbox, `max_det` 300 and `single_label` true. E11 rejects E26-only overrides. Set `config.protocol = yoloe::Protocol::E26` for a matching backend and omit NMS, morphology and stretch.

- `bind_heads` returns indices. `decode_e11` and `decode_e26` borrow the ten vectors during the call and copy boxes, scores and coefficients. Release input tensors after return.
- Keep the reference-counted OpenCV result matrices while using their pixels. They own storage independent of the image, prototypes and SDK.
- Geometry and decode functions hold no model or last-image state. Invalid arguments throw `std::invalid_argument` and allocation errors propagate.

## SDK backend library

`SdkRunner(SdkModel, SdkPreflight)` owns one model and its buffers. Supply `path`, `target`, `variant` and, for private files, `local_float` in `SdkModel`.

- Provide a `void(const SdkModel&)` preflight callback. An exception stops construction before any SDK call.
- Use `make_preflight(expected_model_sha256, label_path)` to verify the board, file, 64-digit SHA-256 and fixed 4585-entry vocabulary. Retain conversion records for local HBMs.
- The adapter checks the SDK stack, one named model, 640×640 NV12 inputs and ten NHWC roles. Output order can vary.
- Inference uploads Y/UV, cleans input caches, submits, waits and releases the task. It invalidates output caches and copies finite FLOAT32 values in semantic order.
- Destruction releases outputs, inputs and the packed model in that order. Failed construction also releases acquired resources.

This example lets the model create the SDK adapter.

```cpp
#include "detect.hpp"
yoloe::Result process_sdk_image(const cv::Mat& image, yoloe::SdkModel model,
                                const std::string& expected_model_sha256,
                                const std::string& label_path) {
    yoloe::Config config;
    config.protocol = model.variant.rfind("26", 0) == 0 ? yoloe::Protocol::E26
                                                        : yoloe::Protocol::E11;
    yoloe::Detector task(model, config,
                      yoloe::make_preflight(expected_model_sha256, label_path));
    return task.predict(image);
}
```

To build the SDK library on a matching board SDK installation:

```sh
cmake -S samples/vision/yoloe/runtime/cpp -B /tmp/yoloe-board-lib \
  -DRDK_TARGET=s100p -DYOLOE_BUILD_SDK=ON
cmake --build /tmp/yoloe-board-lib --parallel 4
```

The library build produces `libyoloe_core.a` and `libyoloe_sdk.a`. With CMake `add_subdirectory`, link `yoloe_sdk`. Host builds default to `YOLOE_BUILD_SDK=OFF`.

- Set `YOLOE_DNN_INCLUDE_DIR` to the directory containing `dnn/hb_dnn.h` and `YOLOE_DNN_LIBRARY` to the matching library.
- Use vendor headers for either hbSys or UCP, never both. UCP requires `YOLOE_UCP_LIBRARY`. Install OpenCV development files for either stack.

### Private conversions

For v8s/m/l, 11s/m/l and 26n/s/m/l/x on all four boards, use a local model with ten FLOAT32 NHWC outputs.

- Python and the launcher take `--target`, `--variant`, `--model-path` and `--local-float-sha256`.
- The native C++ binary takes `--local-float` and `--model-sha256`. Board, digest and tensor checks apply even without a catalog ID.

### Local X5 INT16 classification heads

For mixed precision on YOLOE-11/v8 s, m and l, see the [conversion recipe](../../conversion/README.md#x5-int16). Pass the SHA-256 of `*_cls_int16.bin` with the base variant.

The runtime expects three symmetric scalar SCALE INT16 class heads, seven FP32 heads and full-range NV12 input. It reads the physical strides and restores floating logits on the CPU.

<a id="results-interpretation"></a>
## Results and failure records

```text
outputs/yoloe_cpp/    # Default, override with --output outputs/yoloe_cpp_x5_11s_run1/
  launch-report.json
  configure.stdout.log / configure.stderr.log   # only with --build
  build.stdout.log / build.stderr.log           # when configuration succeeds
  native.stdout.log / native.stderr.log
  result/
    report.json
    annotated.png
    masks/000000.png ...
```

- `launch-report.json` records the publication, model kind, expected/observed digests, effective options, binary and output hashes, argv/cwd, UTC times and exit codes. Logs preserve raw stdout/stderr bytes, including non-UTF-8 data.
- When the manifest omits a checksum, the recorded digest identifies the local file only. For local models the publication ID identifies only the architecture.
- `result/report.json` uses schema `rdk-model-zoo/yoloe-native-run/v1`. It records target, variant, model/image/vocabulary hashes, image shape, options and instances.
- Each instance has a zero-based class ID, fixed label, score, original-image `[x1,y1,x2,y2]` box and mask path and shape.
- PNG masks store 0/255, in-memory masks 0/1. A zero-area ROI keeps its empty axes with `mask: null` and no PNG. Use `annotated.png` for display and the masks for downstream processing.

On failure, read the logs or the terminal if directory creation failed. Retry with a new path. Native validation and signal termination return 2, and the launcher preserves positive native exit codes.

### On-board throughput

Run the Linux binary with the same verified inputs and a fresh output directory. Check [X5 memory limits](../../evaluator/README.md#reference-results) before using two streams.

1. Add `--pipeline-streams 1` and supply the lowercase SHA-256 of the build source manifest using the companion option shown under “Benchmark only” in `yoloe_demo --help`. The binary hashes itself via `/proc/self/exe`.
2. Repeat with 2 streams where memory permits. For capped E26 COCO timing, set `--score-thres 0.001 --max-det 100` in both runs.
3. Read `benchmark.json`. Each stream owns an SDK context and runs three rounds of 20 warmups and 200 timed frames. Throughput uses shared wall time.

Latency covers BGR preprocessing, synchronous inference and mask restoration, excluding file I/O and rendering. Reports include `score_threshold`, `resize_type` and `max_det`. Only E11/v8 includes `nms_threshold` and caps detections at 300 after NMS.

Use the [evaluator](../../evaluator/README.md) separately for full dataset accuracy.
