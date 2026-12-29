English | [简体中文](README_cn.md)

# YOLO26 SemSeg · ADE20K

<a id="overview"></a>
## Overview

Semantic segmentation assigns a class to every pixel. A mobile robot can use the resulting map to distinguish roads from sidewalks and buildings, or to locate floors and furniture indoors.

YOLO26 SemSeg predicts scores for 150 ADE20K classes on an 80×80 grid. The runtime upsamples each score map to 640×640 with bilinear interpolation and picks the highest-scoring class at each pixel. Python also maps the labels back to the original image.

- **Model** [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) in five sizes, `n/s/m/l/x`.
- **Boards** RDK X5, S100, S100P and S600, each with Python and C++ runtimes.

<a id="directory"></a>
## Directory structure

```text
model/          Model download and verification
runtime/python/ Python API and CLI
runtime/cpp/    Native inference and benchmark
conversion/     ONNX export and PTQ recipes
evaluator/      ADE20K evaluation and board benchmarks
test_data/      Example image
tests/          Host regression tests
```

<a id="support-matrix"></a>
## Support matrix

| Target | march | Variant | Runtime | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | Python / C++ | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | Python / C++ | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | Python / C++ | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | Python / C++ | nashp · .hbm |

The downloader fetches each model from public OSS and checks its byte count and SHA-256.

<a id="prerequisites"></a>
## Prerequisites

Use Python 3.10+, PyYAML, NumPy and OpenCV 4.x. Board inference requires the matching RDK system image and hbm_runtime. Allow disk space for the local artifact and three output images.

<a id="quickstart"></a>
## Quick start

On X5, run from `samples/vision/yolo26_semseg`.

```bash
bash model/download_model.sh --target x5 --variant n
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/bus.jpg --output result
```

<a id="expected-results"></a>
## Expected results

On success, the terminal prints `classes` and the number of distinct IDs on the canvas. Open `result/overlay.png` to see the street scene with each predicted region shaded by class.

- `result/canvas.png` stores IDs 0–149 on the 640×640 canvas, including padding.
- `result/labels.png` removes the padding and matches the source image for pixel-level analysis.

See the [reference results](evaluator/README.md#reference-results) for ADE20K accuracy and single- and dual-stream throughput across all four boards and five model sizes.

<a id="entry-points"></a>
## Entry points

- [Model download](model/README.md) and [sample image](test_data/README.md) cover file verification and input preparation.
- [Python](runtime/python/README.md) covers the CLI and stage API. [C++](runtime/cpp/README.md) covers builds, inference and timing.
- [Conversion](conversion/README.md) explains ONNX export and quantization. [Evaluation](evaluator/README.md) covers accuracy and mask comparison.

<a id="license"></a>
## License

Repository code follows the repository [Apache-2.0 license](../../../LICENSE). Upstream model terms are in [AGPL-3.0](conversion/UPSTREAM_NOTICE.md).
