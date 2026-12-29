English | [简体中文](README_cn.md)

# SDDF (Open-Vocabulary Camouflaged Object Detection)

<a id="overview"></a>
## Overview

**Open-Vocabulary Camouflaged Object Detection (OVCOD)** finds concealed objects whose color and texture blend into their surroundings (such as hidden wildlife or camouflaged obstacles) using text-defined categories. It fits wildlife monitoring, inspection, and specialized robotic perception.

SDDF (Specificity-Driven Dynamic Focusing) compares how specifically a text query matches local regions versus the whole image to separate foreground from background. The compiled X5 models embed the 87 OVCOD-D text features offline, predicting multi-scale class scores and boxes on the BPU without a runtime text encoder.

- **Three model scales**: `s` (default), `m`, and `l` balancing real-time edge latency and detection accuracy.
- **Custom vocabulary**: Ships with 87 OVCOD-D classes; re-export and compile via [Model conversion](conversion/README.md) to change classes.
- **Board & runtimes**: RDK X5 Python and C++ BPU inference (mixed INT8 + INT16 quantization).
- **Official sources**: [CVPR 2026 paper](https://arxiv.org/abs/2603.26109) · [SDDF](https://github.com/Zh1fen/SDDF) · [SDDF-RDKX5](https://github.com/Zh1fen/SDDF-RDKX5)

<a id="directory"></a>
## Directory

```text
sddf/
├── model/           # BIN manifest and download scripts
├── runtime/
│   ├── python/      # Python detector and CLI
│   └── cpp/         # C++ detector, CLI, and CMake build
├── conversion/      # ONNX export and X5 compilation
├── evaluator/       # OVCOD-D accuracy and board throughput benchmarks
├── test_data/       # Owl sample image, labels, and reference result
└── tests/           # Host tests and on-board Python/C++ parity tools
```

<a id="support-matrix"></a>
## Supported models

| Model | Target | `--variant` | Runtime | Precision |
| --- | --- | --- | --- | --- |
| SDDF-S | `x5` | `s` (default) | Python / C++ | INT8 + INT16 |
| SDDF-M | `x5` | `m` | Python / C++ | INT8 + INT16 |
| SDDF-L | `x5` | `l` | Python / C++ | INT8 + INT16 |

<a id="prerequisites"></a>
## Prerequisites

- **Board & OS**: RDK X5 with RDK OS ≥ 3.5.0; allow 16–50 MB of disk space per `.bin` model.
- **Python**: System Python 3.10, `hbm_runtime`, OpenCV, NumPy, and PyYAML.
- **C++**: CMake 3.16+, C++17, OpenCV, and X5 DNN SDK.

<a id="quickstart"></a>
## Quick start

From the repository root on RDK X5, download SDDF-S and detect the concealed owl in [owl.jpg](test_data/owl.jpg):

```bash
# 1. Download and verify SHA-256
bash samples/vision/sddf/model/download.sh --target x5 --variant s

# 2. Run Python inference
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant s
```

Change `--variant` to `m` or `l` in both commands for other scales. On a host machine without a board, run `bash samples/vision/sddf/runtime/python/run.sh --dry-run` to validate preprocessing.

<a id="expected-results"></a>
## Expected results

Successful inference exits with code 0 and writes visual and JSON results under `sddf-results/`:

- `sddf-results/result.jpg`: annotated image highlighting detected camouflaged objects.
- `sddf-results/detections.json`: retained bounding boxes in original pixel coordinates with class IDs and scores.

![Owl detected by SDDF-S on RDK X5](test_data/inference.jpg)

See [OVCOD-D accuracy (AP) and RDK X5 throughput (FPS)](evaluator/README.md#reference-results) across all three scales.

<a id="entry-points"></a>
## Entry points

- [Model download](model/README.md) — model list, download scripts, and SHA-256 checksums.
- [Python runtime](runtime/python/README.md) — CLI options and `SDDFDetector` API examples.
- [C++ runtime](runtime/cpp/README.md) — CMake build, execution, and C++ interface.
- [Model conversion](conversion/README.md) — custom vocabulary ONNX export and X5 PTQ compilation.
- [Evaluation](evaluator/README.md) — OVCOD-D accuracy scoring, board timing, and reference tables.
- [Training-to-edge guide](https://github.com/Zh1fen/SDDF/blob/main/docs/training-to-edge.zh-CN.md) — upstream training and deployment workflow.

<a id="license"></a>
## License

The Model Zoo adapter follows the repository [Apache-2.0 license](../../../LICENSE); the sample image retains OVCOD-D terms.

Upstream SDDF and its [deployment scripts](https://github.com/Zh1fen/SDDF-RDKX5/blob/main/LICENSE) use GPL-3.0; the [SDDF weights](https://huggingface.co/Zhan1fen/SDDF) use [GPL-3.0-only](https://www.gnu.org/licenses/gpl-3.0.html).
