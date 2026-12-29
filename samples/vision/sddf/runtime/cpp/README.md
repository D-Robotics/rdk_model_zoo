English | [简体中文](README_cn.md)

# SDDF C++ inference

<a id="overview"></a>
## Overview

The C++ detector uses the X5 DNN SDK to find camouflaged objects in a BGR image. Use the CLI to save labeled boxes or time one or two independent streams.

<a id="directory"></a>
## Directory

- [inc/detect.hpp](inc/detect.hpp) and [src/detect.cpp](src/detect.cpp) define and implement the detector.
- [inc/cli.hpp](inc/cli.hpp) and [src/cli.cpp](src/cli.cpp) handle options, files and timing.
- [run.sh](run.sh) starts `build/sddf`, built from [src/main.cpp](src/main.cpp) and the detector and CLI sources.

<a id="supported-boards"></a>
## Supported boards

RDK X5 · RDK OS ≥ 3.5.0 · DNN 1.24.5 · [SDDF-S/M/L](../../model/README.md) · INT8 + INT16

<a id="dependencies"></a>
## Dependencies

Use the board's `libdnn` and `dnn/hb_dnn.h`, a C++17 compiler and CMake ≥ 3.16. Install OpenCV and cJSON for the CLI, plus PyYAML for model downloads.

```bash
sudo apt install g++ cmake pkg-config libopencv-dev libcjson-dev python3-yaml
```

<a id="build"></a>
## Build

Build on the X5 from the repository root. CMake requires `-DTARGET_PLATFORM=x5`.

```bash
S=samples/vision/sddf
cmake -S "$S/runtime/cpp" -B "$S/runtime/cpp/build" -DTARGET_PLATFORM=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build "$S/runtime/cpp/build" -j4
```

<a id="run"></a>
## Run

Download S and run the bundled image from the repository root. For the last command, replace `owl.jpg` with your image path.

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant s
bash samples/vision/sddf/runtime/cpp/run.sh
bash samples/vision/sddf/runtime/cpp/run.sh --target x5 --variant s --image owl.jpg --show-score --output out
```

<a id="parameters"></a>
## Parameters

Pass each value as a separate argument, as in `--variant s`.

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `x5` | RDK X5 |
| `--variant` | str | `s` | Model size (`s`, `m`, `l`) |
| `--model` | path | — | Use a local BIN in place of the selected release |
| `--image` | path | `test_data/owl.jpg` | Input image |
| `--threshold` | float | `0.001` | Keep sigmoid scores above this value in (0, 1) |
| `--show-score` | flag | `false` | Draw scores as percentages |
| `--output` | path | `sddf-results` | Output directory |
| `--list-models` | flag | `false` | List release files and hashes, then exit |
| `--dry-run` | flag | `false` | Decode and pack the image without inference |
| `--streams` | int | `1` | Benchmark streams (1 or 2) |
| `--frames` | int | `0` | 0 for one image, otherwise at least one frame per stream |
| `--warmup` | int | `8` | Untimed frames per stream (≥ 1) |

<a id="interface-lifecycle"></a>
## Interface and lifetime

Construct one `sddf::SDDFDetector(path, threshold)` per stream and call `predict(image)` serially. The constructor loads the BIN and allocates buffers. The destructor releases both.

1. `preprocess` letterboxes a `CV_8UC3` BGR image to 640 × 640 and returns packed full-range NV12 with resize and padding geometry.
2. `infer` copies six float32 heads into `RawOutputs`. Each stride (8, 16, 32) has 87-channel NCHW class logits and 64-channel NHWC distance logits.
3. `postprocess` decodes DFL distances, restores source coordinates and runs per-class NMS at IoU 0.7. It returns up to 300 detections with `cv::Rect2d` boxes (x, y, width, height).

<a id="results-interpretation"></a>
## Results

Single-image inference exits with code 0 on success and writes two files under `--output`.

- `detections.json` stores the class ID (`cls`, 0–86), `label`, sigmoid `score` and `xyxy` corners in source pixels for each retained box.
- `result.jpg` shows up to 20 boxes after an additional class-agnostic NMS pass at IoU 0.5. Use `--show-score` for percentages or `--threshold 0.01` to filter weak detections.

With `--frames` above zero, the CLI writes `timings.json` and `frames.csv`. See the [benchmark commands](../../evaluator/README.md#command).
