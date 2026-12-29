English | [简体中文](README_cn.md)

# VargConvNet image classification

<a id="overview"></a>
## Overview

VargConvNet classifies objects on RDK X5 using the 1,000 ImageNet categories. Variable group convolution keeps the number of channels per group fixed as the network widens, so layers can reuse similar computation patterns on embedded hardware.

Zhang et al. describe this design in [VarGNet: Variable Group Convolutional Neural Network for Efficient Embedded Computing](https://arxiv.org/abs/1907.05653).

<a id="directory"></a>
## Directory structure

```text
vargconvnet/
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
| `x5` | `vargconvnet` (default) | Packed NV12 224×224 | `.bin` |

<a id="prerequisites"></a>
## Prerequisites

Use a full checkout and the board image’s Python environment with `hbm_runtime`, NumPy, OpenCV and PyYAML. Reserve space for the selected model and output image.

For host tools, install the dependencies from the repository root. Only model conversion needs OpenExplorer (OE).

```bash
# cwd: repository root
python3 -m venv .venv-vargconvnet
source .venv-vargconvnet/bin/activate
python3 -m pip install -r samples/vision/vargconvnet/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

On X5, run these commands from the repository root to download the model and classify the bundled image.

```bash
# cwd: repository root
bash samples/vision/vargconvnet/model/download.sh x5 vargconvnet
python3 samples/vision/vargconvnet/runtime/python/main.py \
  --target x5 --variant vargconvnet \
  --test-img samples/vision/vargconvnet/test_data/box_turtle.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --img-save-path vargconvnet-result.jpg
```

<a id="expected-results"></a>
## Expected results

On success the command exits with code 0, prints the Top-5 class IDs, softmax scores and labels, and saves `vargconvnet-result.jpg`. Omit `--img-save-path` for terminal output only.

The X5 release example for `box_turtle.JPEG` ranks class 37 (box turtle, box tortoise) first with score 0.8582.

![X5 Top-5 — 37 (box turtle, box tortoise)](./test_data/inference.png)

<a id="performance"></a>
## Performance data

See the [evaluation guide](evaluator/README.md#reference-results) for instructions on measuring ImageNet accuracy and latency.

<a id="entry-points"></a>
## Entry points

- [Model files and downloads](model/README.md)
- [Python commands and API](runtime/python/README.md)
- [Export and quantization](conversion/README.md)
- [Datasets and evaluation](evaluator/README.md)

<a id="license"></a>
## License

The sample code follows the repository [Apache-2.0 license](../../../LICENSE). Check the original conversion notices and the upstream terms for each set of weights before redistribution.
