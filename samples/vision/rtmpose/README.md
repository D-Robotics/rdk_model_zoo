English | [简体中文](README_cn.md)

# RTMPose (Top-Down 2D Pose Estimation)

<a id="overview"></a>
## Overview

**Top-Down 2D Pose Estimation** runs downstream of a person or hand detector, predicting per-joint pixel coordinates and confidence scores for action recognition, fitness coaching, gesture control, and human-robot interaction.

RTMPose pairs a lightweight CSPNeXt backbone with **SimCC (Simple Coordinate Classification)** heads that classify horizontal and vertical coordinates as 1D vectors rather than heavy 2D heatmaps, delivering high keypoint precision with fast edge BPU inference.

- **Three model variants**: 17-keypoint body `body-17` (default), 21-keypoint hand `hand-21`, and 133-keypoint whole-body `wholebody-133`.
- **Boards & runtimes**: Python and C++ BPU inference across RDK X5, S100, S100P, and S600.
- **Official source**: [OpenMMLab MMPose v1.3.2](https://github.com/open-mmlab/mmpose/tree/v1.3.2/projects/rtmpose)

<a id="directory"></a>
## Directory

```text
rtmpose/
├── model/           # Board models and download scripts
├── runtime/
│   ├── python/      # Python CLI and RTMPose class
│   └── cpp/         # C++ API, CMake build, and launcher
├── conversion/      # Checkpoints, ONNX export, and OE compilation
├── evaluator/       # Accuracy benchmarks and board timing
├── test_data/       # Sample image and bounding-box coordinates
├── tests/           # Host regression tests and board benchmark source
└── NOTICE           # OpenMMLab attribution
```

<a id="support-matrix"></a>
## Supported boards and models

Both Python and C++ runtimes support all three variants on every board. [Download an S-series HBM](model/README.md) or [compile an X5 BIN](conversion/README.md).

| Target | march | opset | NV12 input | Artifact |
| --- | --- | --- | --- | --- |
| `x5` | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| `s100` | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| `s100p` | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| `s600` | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| `--variant` | id | Input H × W | `simcc_x` | `simcc_y` |
| --- | --- | --- | --- | --- |
| `hand-21` | `hand_21` | 256 × 256 | 1×21×512 | 1×21×512 |
| `body-17` | `body_17` | 256 × 192 | 1×17×384 | 1×17×512 |
| `wholebody-133` | `wholebody_133` | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="prerequisites"></a>
## Prerequisites

- **Board & OS**: RDK OS image with X5 DNN 1.24.5 or S-series UCP/DNN 3.13.6.
- **Python**: Python 3.10, NumPy 1.23, OpenCV 4.6, board `hbm_runtime`, and PyYAML (`python3 -m pip install PyYAML`).
- **C++**: CMake 3.16+, C++17, OpenCV 4.6, and board DNN/UCP SDK.
- **Local compilation**: X5 OE 1.2.8 or S-series OE 3.7.0 (reserve several GB for toolchain, graphs, and calibration images).

<a id="quickstart"></a>
## Quick start

From the repository root on RDK S100, download `body-17` and estimate the pose of the person to the left of the bus (change `TARGET` to `s100p` or `s600` on other S boards):

```bash
export D="$HOME/rtmpose-work" TARGET=s100

# 1. Download and verify SHA-256
bash samples/vision/rtmpose/model/download.sh --target "$TARGET" --variant body-17 \
  --output-dir "$D/models"

# 2. Run Python pose estimation
bash samples/vision/rtmpose/runtime/python/run.sh --target "$TARGET" --variant body-17 \
  --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 \
  --model-path "$D/models/rtmpose_body_17_${TARGET}.hbm" --output-dir "$D/results"
```

For X5, follow [Model conversion](conversion/README.md#toolchain-targets) to export, calibrate, and compile the `.bin` before running with the same image and bounding box.

<a id="expected-results"></a>
## Expected results

On success the command exits with code 0, prints a `1 × 17 × 3` JSON array of `[x, y, score]` keypoints in original image coordinates, and saves the annotated visualization to `$D/results/pose.png`.

See [accuracy and board throughput](evaluator/README.md#reference-results) across all boards and variants.

<a id="entry-points"></a>
## Entry points

- [Model download](model/README.md) — S-series HBM downloads and SHA-256 verification.
- [Python runtime](runtime/python/README.md) — CLI flags and `RTMPose` three-stage API examples.
- [C++ runtime](runtime/cpp/README.md) — CMake build, execution flags, and C++ interface.
- [Model conversion](conversion/README.md) — checkpoints, ONNX export, calibration, and OE compilation.
- [Evaluation](evaluator/README.md) — dataset accuracy metrics, board timing, and reference tables.
- [Sample inputs](test_data/README.md) and [host tests](tests/README.md) — bounding-box selection and offline regression checks.

<a id="license"></a>
## License

Sample code follows the repository [Apache-2.0 license](../../../LICENSE); see [NOTICE](NOTICE) for OpenMMLab attribution. Check upstream checkpoint and training dataset terms separately before redistribution.
