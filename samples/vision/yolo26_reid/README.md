English | [简体中文](README_cn.md)

# YOLO26 ReID (Person Re-identification)

<a id="overview"></a>
## Overview

**Person Re-Identification (ReID)** matches pedestrian crops across different cameras, viewpoints, or timestamps to determine whether they belong to the same person. It typically runs downstream of a person detector in multi-object tracking, cross-camera retrieval, and robot person-following pipelines.

YOLO26 ReID adapts the [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) backbone to map a single person crop into a 512-dimensional L2-normalized appearance embedding. The dot product of two embeddings gives their cosine similarity, with values closer to 1 indicating a stronger visual match.

- **Five model scales**: `n`, `s`, `m`, `l`, and `x` spanning low-latency edge deployment to higher retrieval accuracy.
- **Two weight families**: `MSMT17` pretrained weights (`n` default) target cross-scene generalization; `Market-1501` fine-tuned weights (`*-market`) optimize accuracy on Market-1501.
- **Boards & runtimes**: Python and C++ BPU inference across RDK X5, S100, S100P, and S600.

<a id="directory"></a>
## Directory structure

```text
yolo26_reid/
├── model/            # Downloads and SHA-256 checks
├── runtime/
│   ├── python/       # Python API and CLI
│   └── cpp/          # C++ inference and timing
├── conversion/       # ONNX export and quantization recipes
├── evaluator/        # Market-1501 retrieval and board benchmarks
├── test_data/        # Sample person crop
└── tests/            # Python and C++ host tests
```

<a id="support-matrix"></a>
## Support matrix

All four boards support the ten variants above. The runtime stretches each crop to 448×448 pixels.

| Target | march | Model | NV12 input | Runtime |
| --- | --- | --- | --- | --- |
| `x5` | bayes-e | `bayese` · `.bin` | Packed | Python / C++ |
| `s100` | nash-e | `nashe` · `.hbm` | Y / UV | Python / C++ |
| `s100p` | nash-m | `nashm` · `.hbm` | Y / UV | Python / C++ |
| `s600` | nash-p | `nashp` · `.hbm` | Y / UV | Python / C++ |

<a id="prerequisites"></a>
## Prerequisites

- Use the RDK image for your board (RDK OS 3.5.0 or later recommended on X5). Allow 3.1–36.3 MB of disk space per model.
- **Python** 3.10+, NumPy, OpenCV 4.x and the board's `hbm_runtime`.
- **C++** CMake 3.16+, C++17, OpenCV 4.x and the board DNN SDK (plus UCP on S boards).

<a id="quickstart"></a>
## Quick start

From the repository root on RDK X5, download the model and run [person.jpg](test_data/person.jpg).

```bash
bash samples/vision/yolo26_reid/model/download_model.sh --target x5 --variant n
bash samples/vision/yolo26_reid/runtime/python/run.sh --target x5 --variant n
```

To switch boards or weights, change `--target` or `--variant` in both commands. For example, use `--target s100 --variant n-market` on S100.

<a id="expected-results"></a>
## Expected results

The CLI prints the board and model path, then a JSON array of 512 floats. On success it exits with code 0 and saves the array in `result/embedding.json`. For repeat runs, choose a new `--output` directory or use `--no-save`.

See [Market-1501 accuracy and board throughput](evaluator/README.md#reference-results) for both sets of weights on all four boards.

<a id="entry-points"></a>
## Entry points

- [Models](model/README.md) — select a file and check its SHA-256.
- [Python](runtime/python/README.md) — extract features with `Yolo26ReID.predict()`.
- [C++](runtime/cpp/README.md) — build and run the native executable.
- [Conversion](conversion/README.md) — export ONNX, calibrate and compile.
- [Evaluation](evaluator/README.md) — measure retrieval accuracy, compare Python and C++ and benchmark throughput.
- [Sample input](test_data/README.md) — try your own crop.

<a id="license"></a>
## License

Sample code follows the repository [Apache-2.0 license](../../../LICENSE). See the [upstream AGPL-3.0 notice](conversion/UPSTREAM_NOTICE.md) for Ultralytics and check the terms supplied with your weights and dataset.
