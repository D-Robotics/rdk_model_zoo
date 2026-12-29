English | [简体中文](README_cn.md)

# RepGhost image classification

<a id="overview"></a>
## Overview

RepGhost is a lightweight CNN for image recognition on memory-constrained devices. It learns to reuse features through additive branches that merge into the convolution weights at deployment. This avoids copying feature maps for explicit concatenation.

- **Task** — Classify one image in Python and return the top K predictions from 1,000 ImageNet classes.
- **Sources** — [RepGhost paper](https://arxiv.org/abs/2211.06088) · [ChengpengChen/RepGhost](https://github.com/ChengpengChen/RepGhost)

![Ghost bottleneck and RepGhost bottleneck before and after fusion, Fig. 4](./test_data/RepGhost_architecture.png)

*Ghost bottleneck and RepGhost bottleneck before and after fusion, Fig. 4*

<a id="directory"></a>
## Directory structure

```text
repghost/
├── conversion/  # Export and quantization configuration
├── evaluator/  # Evaluation methods and reference results
├── model/  # Model files and download scripts
├── runtime/python/  # Python inference
├── test_data/  # Example inputs
├── tests/  # Automated tests
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
└── requirements-host.txt  # Python dependencies
```

<a id="support-matrix"></a>
## Support matrix

| Board (`--target`) | Variants (`--variant`) | Runtime | Model input |
| --- | --- | --- | --- |
| `x5` | `100`, `111`, `130`, `150`, `200` | Python | 224×224 packed NV12 |
| `x5` | `timm-100-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-111-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-130-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-150-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-200-in1k` | Python | 224×224 packed NV12 |
| `s100` / `s100p` / `s600` | `timm-100-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-111-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-130-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-150-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-200-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |

X5 defaults to `100`. For S-series boards, specify the full variant name when [downloading the model](model/README.md#preparation) and running inference.

<a id="prerequisites"></a>
## Prerequisites

- Use the Python 3 environment on the target board with its matching `hbm_runtime`, NumPy, OpenCV and PyYAML. The `timm-` variants also require Pillow.
- Download the model from the release server or copy it to the [expected path](model/README.md#local-paths) on the board.

For host-side model selection, run these commands from the repository root.

```bash
python3 -m venv .venv-repghost
source .venv-repghost/bin/activate
python3 -m pip install -r samples/vision/repghost/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

From the repository root on X5, download `100` and classify the bundled `ibex.JPEG`.

```bash
bash samples/vision/repghost/model/download.sh x5 100
python3 samples/vision/repghost/runtime/python/main.py --target x5 --variant 100 \
  --img-save-path repghost-result.jpg
```

<a id="expected-results"></a>
## Expected results

The downloader prints the file path and SHA-256. Inference exits with code 0, prints the top five class IDs, labels and scores, and saves `repghost-result.jpg`. Omit `--img-save-path` for terminal output only.

In the X5 release example below, the highest-ranked class is 350 (ibex, Capra ibex).

![X5 Top-5 predictions · ibex.JPEG](./test_data/inference.png)

<a id="performance"></a>
## Performance

See the [X5 reference results](evaluator/README.md#reference-results) for Top-1 accuracy, latency, FPS and measurement conditions.

<a id="entry-points"></a>
## Entry points

- [Download models and check SHA-256 digests](model/README.md)
- [Run the Python CLI or call `predict`](runtime/python/README.md)
- [Export ONNX models, calibrate and compile](conversion/README.md)
- [Evaluate on ImageNet and interpret metrics](evaluator/README.md)

<a id="license"></a>
## License

The sample code follows the repository [Apache-2.0 license](../../../LICENSE). Check the original notices in the conversion YAML files and the upstream terms for each model and its weights before redistribution.
