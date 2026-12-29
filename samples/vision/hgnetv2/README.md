English | [简体中文](README_cn.md)

# HGNetV2 image classification

<a id="overview"></a>
## Overview

HGNetV2 combines shallow and deep features in each HG-Block to recognize objects at different scales. Stacked 2×2 convolutions in the stem and learnable downsampling preserve local detail. The same backbone also serves detection and segmentation models.

- **Task** — Classify one image in Python and return the top K predictions from 1,000 ImageNet classes.
- **Sources** — [HGNetV2 in PaddleClas](https://github.com/PaddlePaddle/PaddleClas/blob/develop/docs/en/models/ImageNet1k/PP-HGNetV2.md)

<a id="directory"></a>
## Directory structure

```text
hgnetv2/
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
| `x5` | `b0`, `b1`, `b2`, `b3`, `b4` | Python | 224×224 packed NV12 |
| `x5` | `timm-b0-ssld-stage2-ft-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-b1-ssld-stage2-ft-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-b2-ssld-stage2-ft-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-b3-ssld-stage2-ft-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-b4-ssld-stage2-ft-in1k` | Python | 224×224 packed NV12 |
| `s100` / `s100p` / `s600` | `timm-b0-ssld-stage2-ft-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-b1-ssld-stage2-ft-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-b2-ssld-stage2-ft-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-b3-ssld-stage2-ft-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-b4-ssld-stage2-ft-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |

X5 defaults to `b0`. For S-series boards, specify the full variant name when [downloading the model](model/README.md#preparation) and running inference.

<a id="prerequisites"></a>
## Prerequisites

- Use the Python 3 environment on the target board with its matching `hbm_runtime`, NumPy, OpenCV and PyYAML. The `timm-` variants also require Pillow.
- Download the model from the release server or copy it to the [expected path](model/README.md#local-paths) on the board.

For host-side model selection, run these commands from the repository root.

```bash
python3 -m venv .venv-hgnetv2
source .venv-hgnetv2/bin/activate
python3 -m pip install -r samples/vision/hgnetv2/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

From the repository root on X5, download `b0` and classify the bundled `sandbar.JPEG`.

```bash
bash samples/vision/hgnetv2/model/download.sh x5 b0
python3 samples/vision/hgnetv2/runtime/python/main.py --target x5 --variant b0 \
  --img-save-path hgnetv2-result.jpg
```

<a id="expected-results"></a>
## Expected results

The downloader prints the file path and SHA-256. Inference exits with code 0, prints the top five class IDs, labels and scores, and saves `hgnetv2-result.jpg`. Omit `--img-save-path` for terminal output only.

In the X5 release example below, the highest-ranked class is 977 (sandbar, sand bar).

![X5 Top-5 predictions · sandbar.JPEG](./test_data/result.jpg)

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
