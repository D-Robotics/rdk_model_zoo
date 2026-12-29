English | [简体中文](README_cn.md)

# EdgeNeXt image classification

<a id="overview"></a>
## Overview

EdgeNeXt combines convolution and attention for mobile image classification. Its four-stage pyramid uses split depthwise transpose attention (SDTA) to combine local detail from 3×3 branches with information from across the image.

Use the Python sample to tag photos. It ranks 1,000 ImageNet classes and returns the Top-K class IDs, labels and scores.

[Paper](https://arxiv.org/abs/2206.10589) · [mmaaz60/EdgeNeXt](https://github.com/mmaaz60/EdgeNeXt)

![EdgeNeXt architecture: four-stage pyramid with NxN convolution encoder
and SDTA encoder details](./test_data/EdgeNeXt_architecture.png)

*The four-stage pyramid (top), convolution encoder (bottom left) and SDTA encoder (bottom right).*

<a id="directory"></a>
## Directory structure

```text
edgenext/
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
| `x5` | `base`<br>`small`<br>`x_small`<br>`xx_small` | 224×224 |
| `x5` | `timm-xx-small-in1k`<br>`timm-x-small-in1k`<br>`timm-small-usi-in1k`<br>`timm-base-usi-in1k` | 224×224 |
| `s100` / `s100p` / `s600` | `timm-base-usi-in1k-s-int16-o1-20261103`<br>`timm-small-usi-in1k-s-int16-o1-20261103`<br>`timm-x-small-in1k-s-int16-o1-20261103`<br>`timm-xx-small-in1k-s-int16-o1-20261103` | 224×224 |

X5 defaults to `base`. Select an S-series variant explicitly with `--variant`.

Use the same target and variant for [download](model/README.md#preparation) and inference.

<a id="prerequisites"></a>
## Prerequisites

- On the board, use the Python environment with the matching `hbm_runtime`, NumPy, OpenCV and PyYAML. Install Pillow for center-crop variants.
- For host inspection with `--list-models` or `--dry-run`, install the dependencies from the repository root.

```bash
python3 -m venv .venv-edgenext
source .venv-edgenext/bin/activate
python3 -m pip install -r samples/vision/edgenext/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

On an X5 with network access, run these commands from the repository root to classify `Zebra.jpg`.

```bash
bash samples/vision/edgenext/model/download.sh x5 base
python3 samples/vision/edgenext/runtime/python/main.py --target x5 --variant base \
  --img-save-path edgenext-result.jpg
```

<a id="expected-results"></a>
## Expected results

The command exits with code 0, prints the Top-5 class IDs, scores and labels, and saves `edgenext-result.jpg` in the current directory. Omit `--img-save-path` for text output only.

The X5 reference image shows the Top-5 predictions for `Zebra.jpg`. Class 340 (zebra) ranks first.

![Reference inference result on X5: zebra test image with the top-5
overlay, rank 1 class 340 (zebra)](./test_data/inference.png)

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
