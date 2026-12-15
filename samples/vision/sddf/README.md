English | [简体中文](README_cn.md)

# SDDF · Open-vocabulary camouflaged object detection

<a id="overview"></a>
## Overview

SDDF compares local and global text responses to find objects that blend into their surroundings. The X5 model embeds 87 OVCOD-D categories at export. Changing the vocabulary requires a new export and compilation.

[SDDF](https://github.com/Zh1fen/SDDF) · [SDDF-RDKX5](https://github.com/Zh1fen/SDDF-RDKX5) · [CVPR 2026](https://arxiv.org/abs/2603.26109)

<a id="directory"></a>
## Directory

`model/` prepares the BIN, `runtime/python/` and `runtime/cpp/` run it, `conversion/` builds it and `evaluator/` measures it. `test_data/` contains the owl image and labels. `tests/` runs offline.

<a id="support-matrix"></a>
## Supported models

| Model | Target | Python / C++ | INT8 + INT16 |
| --- | --- | --- | --- |
| SDDF-S | X5 | ✓ / ✓ | s · mixed |
| SDDF-M | X5 | ✓ / ✓ | m · mixed |
| SDDF-L | X5 | ✓ / ✓ | l · mixed |

<a id="prerequisites"></a>
## Prerequisites

Use RDK X5 with RDK OS 3.5 or later, system Python 3.10, `hbm_runtime`, OpenCV, NumPy and PyYAML. Run all commands from the repository root.

<a id="quickstart"></a>
## Quick start

Download the mixed-precision SDDF-S BIN and run it on the owl image.

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant s
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant s
```

For M or L, choose the matching pair of commands.

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant m
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant m

bash samples/vision/sddf/model/download.sh --target x5 --variant l
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant l
```

On a host, check preprocessing without a BIN or BPU.

```bash
python3 samples/vision/sddf/runtime/python/main.py --dry-run --target x5
```

<a id="expected-results"></a>
## Expected results

Open `sddf-results/result.jpg` and `sddf-results/detections.json`. The example below was generated on RDK X5 with the SDDF-S mixed-precision BIN.

The preview shows boxes and class names. Class-agnostic NMS keeps the highest-scoring box among overlapping candidates at IoU 0.5 and draws up to 20 objects. JSON retains all results and raw scores after per-class NMS.

Add `--show-score` to display raw sigmoid scores as percentages. The default threshold is 0.001. Try `--threshold 0.01` to reduce clutter.

![Owl, SDDF-S on RDK X5](test_data/inference.jpg)

<a id="entry-points"></a>
## Entry points

[Models](model/README.md) · [Python](runtime/python/README.md) · [C++](runtime/cpp/README.md) · [Conversion](conversion/README.md) · [AP and FPS](evaluator/README.md) · [Training to deployment](https://github.com/Zh1fen/SDDF/blob/main/docs/training-to-edge.md)

<a id="license"></a>
## License

The Model Zoo adapter follows the repository [Apache-2.0](../../../LICENSE) license. Upstream SDDF and its separately fetched [deployment scripts](https://github.com/Zh1fen/SDDF-RDKX5/blob/main/LICENSE) use GPL-3.0. The [SDDF weights](https://huggingface.co/Zhan1fen/SDDF) use [GPL-3.0-only](https://www.gnu.org/licenses/gpl-3.0.html). The sample image retains the OVCOD-D terms.
