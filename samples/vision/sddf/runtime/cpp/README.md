English | [简体中文](README_cn.md)

# SDDF C++ inference

<a id="overview"></a>
## Overview

Use the X5 DNN SDK directly. Run the commands below from the repository root.

<a id="directory"></a>
## Directory

`inc/detect.hpp` defines the API. `src/detect.cpp` implements inference. `src/cli.cpp` handles arguments, artifacts and timing. `src/main.cpp` is the entry point.

<a id="supported-boards"></a>
## Supported boards

RDK X5 · RDK OS 3.5.0 · SDDF-S/M/L · INT8 + INT16

<a id="dependencies"></a>
## Dependencies

Use the system `libdnn` and `dnn/hb_dnn.h` with g++, CMake, pkg-config, libopencv-dev and libcjson-dev.

<a id="build"></a>
## Build

```bash
S=samples/vision/sddf
cmake -S "$S/runtime/cpp" -B "$S/runtime/cpp/build" -DTARGET_PLATFORM=x5 -DCMAKE_BUILD_TYPE=Release
cmake --build "$S/runtime/cpp/build" -j4
```

<a id="run"></a>
## Run

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant s
bash samples/vision/sddf/runtime/cpp/run.sh --target x5 --variant s
```

<a id="parameters"></a>
## Parameters

| Argument | Default | Meaning |
| --- | --- | --- |
| `--target` | x5 | X5 |
| `--variant` | s | s, m, l |
| `--model` | — | Override BIN |
| `--image` | owl.jpg | Input image |
| `--threshold` | 0.001 | Raw score cutoff |
| `--show-score` | false | Draw raw scores as percentages |
| `--output` | sddf-results | Output directory |
| `--list-models` | — | List artifacts |
| `--dry-run` | — | Preprocess only |
| `--streams` | 1 | One or two benchmark streams |
| `--frames` | 0 | Total frames, zero runs one image |
| `--warmup` | 8 | Warmup frames per stream |

<a id="interface-lifecycle"></a>
## Interface and lifetime

Each stream owns one reusable `SDDFDetector`. Its destructor releases the graph and buffers. `predict` calls `preprocess`, `infer` and `postprocess`. The BGR image is letterboxed to 640 × 640 and packed as full-range NV12. DFL decoding and class-wise NMS produce source-image coordinates.

<a id="results-interpretation"></a>
## Results

`detections.json` contains zero-based classes, labels, scores and xyxy coordinates. `result.jpg` shows up to 20 detections after class-agnostic NMS at IoU 0.5. Timing runs produce `timings.json` and `frames.csv`. [Evaluation](../../evaluator/README.md)
