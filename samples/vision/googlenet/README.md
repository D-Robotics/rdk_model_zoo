English | [简体中文](README_cn.md)

# GoogLeNet image classification

<a id="overview"></a>
## Overview

GoogLeNet won the 2014 ImageNet classification challenge. Its 22-layer backbone uses Inception modules to combine features at several scales, helping the classifier recognize objects of different sizes.

The Python sample ranks ImageNet-1k classes for a single image and can save the Top-5 labels on the image.

- **Paper**: [Going Deeper with Convolutions](https://arxiv.org/abs/1409.4842)
- **Reference Implementation**: [torchvision/models/googlenet.py](https://github.com/pytorch/vision/blob/main/torchvision/models/googlenet.py)

![Inception](./test_data/GoogLeNet_architecture.png)

Figure 2 of the paper shows how 1×1 convolutions reduce channel counts before the 3×3 and 5×5 branches and after pooling. The module concatenates all four branches.

<a id="directory"></a>
## Directory structure

```text
googlenet/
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
| `x5` | `googlenet` (default) | Packed NV12 224×224 | `.bin` |
| `s100` / `s100p` / `s600` | `torchvision-021-crop224-int16-o1-20261103` | NV12 Y/UV 224×224 | `.hbm` |

For S-series boards, specify both `--target` and the full `--variant` from the table. See [model preparation](model/README.md#preparation) for commands.

The S-series HBMs are available for download and `--dry-run`. The Python classifier omits the 256-pixel resize setting required for their center crop, so use X5 for the inference example.

<a id="prerequisites"></a>
## Prerequisites

Use a full checkout and the board image’s Python environment with `hbm_runtime`, NumPy, OpenCV and PyYAML. Reserve space for the selected model and output image.

For host tools, install the dependencies from the repository root. Only model conversion needs OpenExplorer (OE).

```bash
# cwd: repository root
python3 -m venv .venv-googlenet
source .venv-googlenet/bin/activate
python3 -m pip install -r samples/vision/googlenet/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

On X5, run these commands from the repository root to download the model and classify the bundled image.

```bash
# cwd: repository root
bash samples/vision/googlenet/model/download.sh x5 googlenet
python3 samples/vision/googlenet/runtime/python/main.py \
  --target x5 --variant googlenet \
  --test-img samples/vision/googlenet/test_data/indigo_bunting.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --img-save-path googlenet-result.jpg
```

<a id="expected-results"></a>
## Expected results

On success the command exits with code 0, prints the Top-5 class IDs, softmax scores and labels, and saves `googlenet-result.jpg`. Omit `--img-save-path` for terminal output only.

The X5 release example for `indigo_bunting.JPEG` ranks class 14 (indigo bunting) first.

![X5 Top-5 — 14 (indigo bunting)](./test_data/inference.png)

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

The sample code follows the repository [Apache-2.0 license](../../../LICENSE). Check the original conversion notices and the upstream terms for each set of weights before redistribution. See the [TorchVision notice](conversion/UPSTREAM_NOTICE.md).
