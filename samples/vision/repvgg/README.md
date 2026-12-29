English | [简体中文](README_cn.md)

# RepVGG image classification

<a id="overview"></a>
## Overview

RepVGG uses a simple stack of 3×3 convolutions and ReLU activations for on-device image classification. Structural reparameterization folds the training-time identity and 1×1 convolution branches into the 3×3 kernels, so each block has a single inference path.

- **Task** — Classify one image in Python and return the top K predictions from 1,000 ImageNet classes.
- **Sources** — [RepVGG paper](https://arxiv.org/abs/2101.03697) · [DingXiaoH/RepVGG](https://github.com/DingXiaoH/RepVGG)

![ResNet and the training and inference structures of RepVGG, Fig. 2](./test_data/RepVGG_architecture.png)

*ResNet and the training and inference structures of RepVGG, Fig. 2*

<a id="directory"></a>
## Directory structure

```text
repvgg/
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
| `x5` | `a0`, `a1`, `a2`, `b0`, `b1g2`, `b1g4` | Python | 224×224 packed NV12 |
| `x5` | `timm-a0-rvgg-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-a1-rvgg-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-a2-rvgg-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-b0-rvgg-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-b1g4-rvgg-in1k` | Python | 224×224 packed NV12 |
| `s100` / `s100p` / `s600` | `timm-a0-rvgg-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-a1-rvgg-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-a2-rvgg-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-b0-rvgg-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-b1g4-rvgg-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |

X5 defaults to `a0`. For S-series boards, specify the full variant name when [downloading the model](model/README.md#preparation) and running inference.

<a id="prerequisites"></a>
## Prerequisites

- Use the Python 3 environment on the target board with its matching `hbm_runtime`, NumPy, OpenCV and PyYAML. The `timm-` variants also require Pillow.
- Download the model from the release server or copy it to the [expected path](model/README.md#local-paths) on the board.

For host-side model selection, run these commands from the repository root.

```bash
python3 -m venv .venv-repvgg
source .venv-repvgg/bin/activate
python3 -m pip install -r samples/vision/repvgg/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

From the repository root on X5, download `a0` and classify the bundled `gooze.JPEG`.

```bash
bash samples/vision/repvgg/model/download.sh x5 a0
python3 samples/vision/repvgg/runtime/python/main.py --target x5 --variant a0 \
  --img-save-path repvgg-result.jpg
```

<a id="expected-results"></a>
## Expected results

The downloader prints the file path and SHA-256. Inference exits with code 0, prints the top five class IDs, labels and scores, and saves `repvgg-result.jpg`. Omit `--img-save-path` for terminal output only.

In the X5 release example below, the highest-ranked class is 99 (goose).

![X5 Top-5 predictions · gooze.JPEG](./test_data/inference.png)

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
