English | [简体中文](README_cn.md)

# SDDF · Open-vocabulary camouflaged object detection

<a id="overview"></a>
## Overview

SDDF (Specificity-Driven Dynamic Focusing) locates objects that blend into their surroundings. In wildlife monitoring, for example, it can pick out an owl whose feathers match the rocks around it.

SDDF compares how strongly a text description matches a region and the whole image. The X5 graph embeds text features for 87 OVCOD-D classes and predicts class scores and box offsets at three scales.

- **Input and output** · The model takes a 640 × 640 NV12 image. The detector returns classes, scores and boxes in original image pixels.
- **Board** · RDK X5 with Python or C++. To change the vocabulary, [export and compile again](conversion/README.md).
- **Sources** · [CVPR 2026 paper](https://arxiv.org/abs/2603.26109) · [SDDF](https://github.com/Zh1fen/SDDF) · [SDDF-RDKX5](https://github.com/Zh1fen/SDDF-RDKX5)

<a id="directory"></a>
## Directory

```text
sddf/
├── model/           # BIN manifest and download scripts
├── runtime/
│   ├── python/      # Python detector and CLI
│   └── cpp/         # C++ detector, CLI and CMake build
├── conversion/      # ONNX export and X5 compilation
├── evaluator/       # Accuracy and throughput measurements
├── test_data/       # Owl image, labels and example result
└── tests/           # Host tests and on-board Python/C++ comparison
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

- RDK X5 with RDK OS ≥ 3.5.0 and 16–50 MB of free space per BIN.
- System Python 3.10, `hbm_runtime`, OpenCV, NumPy and PyYAML.

<a id="quickstart"></a>
## Quick start

From the repository root on X5, download SDDF-S and run it on the [owl image](test_data/owl.jpg). For M or L, change `--variant` in both commands to `m` or `l`.

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant s
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant s
```

On a development host, use `bash samples/vision/sddf/runtime/python/run.sh --dry-run` to check image preprocessing without a BIN.

<a id="expected-results"></a>
## Expected results

Successful inference exits with code 0. Open `sddf-results/result.jpg` to see the owl and `sddf-results/detections.json` for all retained boxes and scores.

![Owl detected by SDDF-S on RDK X5](test_data/inference.jpg)

Compare all three sizes in the [OVCOD-D accuracy and X5 throughput tables](evaluator/README.md#reference-results).

<a id="entry-points"></a>
## Entry points

- [Model download and checksums](model/README.md) · [Python API](runtime/python/README.md) · [C++ build and API](runtime/cpp/README.md)
- [Model conversion](conversion/README.md) · [Evaluation](evaluator/README.md) · [Training to deployment](https://github.com/Zh1fen/SDDF/blob/main/docs/training-to-edge.md)

<a id="license"></a>
## License

The Model Zoo adapter follows the repository [Apache-2.0 license](../../../LICENSE). The sample image retains the OVCOD-D terms.

Upstream SDDF and its [deployment scripts](https://github.com/Zh1fen/SDDF-RDKX5/blob/main/LICENSE) use GPL-3.0. The [SDDF weights](https://huggingface.co/Zhan1fen/SDDF) use [GPL-3.0-only](https://www.gnu.org/licenses/gpl-3.0.html).
