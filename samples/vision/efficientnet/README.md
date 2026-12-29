English | [简体中文](README_cn.md)

# EfficientNet image classification

<a id="overview"></a>
## Overview

EfficientNet starts from a network found by architecture search and scales depth, width and input resolution together. The Lite models offer a choice of input resolutions for edge devices.

Use the Python sample to tag photos. It ranks 1,000 ImageNet classes and returns the Top-K class IDs, labels and scores.

- [Paper](https://arxiv.org/abs/1905.11946)
- [TensorFlow TPU EfficientNet-Lite](https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet)
- [EfficientNet-PyTorch](https://github.com/lukemelas/EfficientNet-PyTorch)

![Model scaling](./test_data/efficientnet_architecture.png)

*Compound scaling (Figure 2 of the paper): baseline network (a),
conventional single-dimension scaling (b)–(d), and the compound scaling
(e) that uniformly scales width, depth, and resolution with a fixed
ratio.*

<a id="directory"></a>
## Directory structure

```text
efficientnet/
├── conversion/  # Export and quantization configuration
├── evaluator/  # Evaluation commands and metrics
├── model/  # Model files and download scripts
├── runtime/  # Python inference
├── test_data/  # Example inputs
├── tests/  # Automated tests
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
└── requirements-host.txt  # Python dependencies
```

<a id="support-matrix"></a>
## Support matrix

| Target | Python `--variant` | NV12 input |
| --- | --- | --- |
| `x5` | `b2`<br>`b3`<br>`b4` | 224×224 |
| `x5` | `timm-b2-ra-in1k`<br>`timm-b3-ra2-in1k`<br>`timm-b4-ra2-in1k` | 224×224 |
| `s100` / `s100p` / `s600` | `timm-b2-ra-in1k-s-int16-o1-20261103`<br>`timm-b3-ra2-in1k-s-int16-o1-20261103`<br>`timm-b4-ra2-in1k-s-int16-o1-20261103` | 224×224 |
| `s100` / `s600` | `lite0` | 224×224 |
| `s100` / `s600` | `lite1` | 240×240 |
| `s100` / `s600` | `lite2` | 260×260 |
| `s100` / `s600` | `lite3` | 300×300 |
| `s100` / `s600` | `lite4` | 380×380 |

X5 defaults to `b2`. S100 and S600 default to `lite0`. On S100P, specify a `timm-` variant with `--variant`.

Use the same target and variant for [download](model/README.md#preparation) and inference.

<a id="prerequisites"></a>
## Prerequisites

- On the board, use the Python environment with the matching `hbm_runtime`, NumPy, OpenCV and PyYAML. Install Pillow for center-crop variants.
- For host inspection with `--list-models` or `--dry-run`, install the dependencies from the repository root.

```bash
python3 -m venv .venv-efficientnet
source .venv-efficientnet/bin/activate
python3 -m pip install -r samples/vision/efficientnet/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

On an X5 with network access, run these commands from the repository root to classify `Scottish_deerhound.JPEG`.

```bash
bash samples/vision/efficientnet/model/download.sh x5 b2
python3 samples/vision/efficientnet/runtime/python/main.py --target x5 --variant b2 \
  --img-save-path efficientnet-result.jpg
```

<a id="expected-results"></a>
## Expected results

The command exits with code 0, prints the Top-5 class IDs, scores and labels, and saves `efficientnet-result.jpg` in the current directory. Omit `--img-save-path` for text output only.

For the default image, look for a deerhound among the Top-5 results. The X5 example below uses `--test-img samples/vision/efficientnet/test_data/redshank.JPEG`.

![Inference result](./test_data/inference.png)

*Reference inference result from the X5 release: the bundled
[redshank.JPEG](test_data/redshank.JPEG) ranks `redshank` first, followed
by ruddy turnstone, water ouzel, oystercatcher, and dowitcher.*

<a id="performance"></a>
See [reference results](evaluator/README.md#reference-results) for published Top-1 accuracy, latency, throughput and measurement conditions.

<a id="entry-points"></a>
## Entry points

- Model preparation: [model/README.md](model/README.md)
- Python runtime: [runtime/python/README.md](runtime/python/README.md)
- Conversion: [conversion/README.md](conversion/README.md)
- Evaluation: [evaluator/README.md](evaluator/README.md)

<a id="license"></a>
## License

The sample code uses the repository’s [Apache-2.0 license](../../../LICENSE). Models and weights follow the terms of their upstream projects and [individual checkpoints](conversion/README.md#source-model).
