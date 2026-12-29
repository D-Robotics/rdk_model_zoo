English | [简体中文](README_cn.md)

# ResNeXt image classification

<a id="overview"></a>
## Overview

ResNeXt-50 32×4d classifies images using a residual network with 32 parallel groups in each 3×3 convolution. Increasing the group count lets the network learn more transformations at a compute cost close to ResNet-50.

The Python sample ranks ImageNet-1k classes for a single image and can save the Top-5 labels on the image.

- **Paper**: [Aggregated Residual Transformations for Deep Neural Networks](https://arxiv.org/abs/1611.05431)
- **Reference Implementation**: [facebookresearch/ResNeXt](https://github.com/facebookresearch/ResNeXt)

![ResNeXt-50 / ResNet-50](./test_data/ResNeXt_architecture.png)

Table 1 of the paper compares ResNeXt-50 with ResNet-50. The two networks have 25.0 and 25.5 M parameters and require 4.2 and 4.1 G FLOPs, respectively.

<a id="directory"></a>
## Directory structure

```text
resnext/
├── conversion/  # Export and quantization configuration
├── evaluator/  # Evaluation instructions and metrics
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

| Target | Python `--variant` | Model input | File |
| --- | --- | --- | --- |
| `x5` | `50_32x4d` (default) | Packed NV12 224×224 | `.bin` |
| `x5` | `timm-50-32x4d-a1h-in1k` | Packed NV12 224×224 | `.bin` |
| `s100` / `s100p` / `s600` | `timm-50-32x4d-a1h-in1k-s-int16-o1-20261103` | NV12 Y/UV 224×224 | `.hbm` |

For S-series boards, specify both `--target` and the full `--variant` from the table. See [model preparation](model/README.md#preparation) for commands.

<a id="prerequisites"></a>
## Prerequisites

Use a full checkout and the board image’s Python environment with `hbm_runtime`, NumPy, OpenCV and PyYAML. Reserve space for the selected model and output image. Install `Pillow>=9.1` for timm variants.

For host tools, install the dependencies from the repository root. Only model conversion needs OpenExplorer (OE).

```bash
# cwd: repository root
python3 -m venv .venv-resnext
source .venv-resnext/bin/activate
python3 -m pip install -r samples/vision/resnext/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

On X5, run these commands from the repository root to download the model and classify the bundled image.

```bash
# cwd: repository root
bash samples/vision/resnext/model/download.sh x5 50_32x4d
python3 samples/vision/resnext/runtime/python/main.py \
  --target x5 --variant 50_32x4d \
  --test-img samples/vision/resnext/test_data/bee_eater.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --img-save-path resnext-result.jpg
```

<a id="expected-results"></a>
## Expected results

On success the command exits with code 0, prints the Top-5 class IDs, softmax scores and labels, and saves `resnext-result.jpg`. Omit `--img-save-path` for terminal output only.

The X5 release example for `bee_eater.JPEG` ranks class 92 (bee eater) first.

![X5 Top-5 — 92 (bee eater)](./test_data/inference.png)

<a id="performance"></a>
## Performance data

See the [X5 reference results](evaluator/README.md#reference-results) for x5-v1.1.3 Top-1 accuracy, latency, FPS and measurement conditions.

<a id="entry-points"></a>
## Entry points

- [Model files and downloads](model/README.md)
- [Python commands and API](runtime/python/README.md)
- [Export and quantization](conversion/README.md)
- [Datasets and evaluation](evaluator/README.md)

<a id="license"></a>
## License

The sample code follows the repository [Apache-2.0 license](../../../LICENSE). Check the original conversion notices and the upstream terms for each set of weights before redistribution.
