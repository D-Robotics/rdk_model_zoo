English | [简体中文](README_cn.md)

# RTMPose top-down 2D pose estimation

<a id="overview"></a>
## Overview

RTMPose estimates 2D human poses one person at a time. It takes a box from a person detector and returns joint positions for action recognition, fitness coaching or human–robot interaction.

The CSPNeXt backbone extracts features from each crop. The SimCC head classifies horizontal and vertical positions separately, locating 17 COCO keypoints quickly and accurately without a 2D heatmap.

- **Models** — `body-17` (default), `hand-21` and `wholebody-133`
- **Boards** — RDK X5, S100, S100P and S600
- **Languages** — Python and C++
- **Source** — [OpenMMLab MMPose v1.3.2](https://github.com/open-mmlab/mmpose/tree/v1.3.2/projects/rtmpose)

<a id="directory"></a>
## Directory

```text
rtmpose/
├── model/           # Board models and download scripts
├── runtime/python/  # Python CLI and RTMPose class
├── runtime/cpp/     # C++ API, CMake and launcher
├── conversion/      # Checkpoints, ONNX export and OE compilation
├── evaluator/       # Accuracy and throughput measurements
├── test_data/       # Example image and box coordinates
├── tests/           # Host regression tests and board benchmark source
└── NOTICE           # OpenMMLab attribution
```

<a id="support-matrix"></a>
## Supported boards and models

Both runtimes support all three variants on every board. [Download an S-series HBM](model/README.md) or [compile an X5 BIN](conversion/README.md).

| Target | march | opset | NV12 | File |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="prerequisites"></a>
## Prerequisites

- **RDK OS** with X5 DNN 1.24.5 or S-series UCP/DNN 3.13.6
- **Python 3.10** with NumPy 1.23, OpenCV 4.6, the board's `hbm_runtime` and PyYAML (`python3 -m pip install PyYAML`)
- **Local compilation** with X5 OE 1.2.8 or S OE 3.7.0. Allow several GB for dependencies, graphs and calibration images. Memory use grows with crop count.

<a id="quickstart"></a>
## Quick start

From the repository root on RDK S100, download `body-17` and run it on the person to the left of the bus. For S100P or S600, change `TARGET` to `s100p` or `s600`.

```bash
export D="$HOME/rtmpose-work" TARGET=s100
bash samples/vision/rtmpose/model/download.sh --target "$TARGET" --variant body-17 \
  --output-dir "$D/models"
bash samples/vision/rtmpose/runtime/python/run.sh --target "$TARGET" --variant body-17 \
  --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 \
  --model-path "$D/models/rtmpose_body_17_${TARGET}.hbm" --output-dir "$D/results"
```

For X5, follow the [export, calibration and board run](conversion/README.md#toolchain-targets) with the same image and box.

<a id="expected-results"></a>
## Expected results

On success the command exits with code 0 and prints a `1 × 17 × 3` JSON array. Each row gives `[x, y, score]` in source image coordinates. Open `$D/results/pose.png` to see yellow points on the selected person.

See [accuracy and board throughput](evaluator/README.md#reference-results) for all variants.

<a id="entry-points"></a>
## Guides

- [Models](model/README.md) and [conversion](conversion/README.md) cover downloads, checksums and local builds.
- [Python](runtime/python/README.md) and [C++](runtime/cpp/README.md) describe CLI options and model APIs.
- [Sample inputs](test_data/README.md), [evaluation](evaluator/README.md) and [host tests](tests/README.md) cover box selection, metrics and regression checks.

<a id="license"></a>
## License

Sample code follows [Apache-2.0](../../../LICENSE). See [NOTICE](NOTICE) for OpenMMLab attribution. Check upstream checkpoint and training dataset terms separately before redistribution.
