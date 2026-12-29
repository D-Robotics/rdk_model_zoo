English | [简体中文](README_cn.md)

# ConvNeXt image classification

<a id="overview"></a>
## Overview

ConvNeXt adapts ResNet for image classification with 7×7 depthwise convolutions that capture a wider area of the image. Its residual blocks use LayerNorm and fewer activations, with GELU in place of ReLU.

Use the Python sample to tag photos. It ranks 1,000 ImageNet classes and returns the Top-K class IDs, labels and scores.

[Paper](https://arxiv.org/abs/2201.03545) · [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt)

![ConvNeXt block compared with the ResNet and Swin Transformer
blocks](./test_data/ConvNeXt_Block.png)

*From left to right, the Swin Transformer, ResNet and ConvNeXt blocks.*

<a id="directory"></a>
## Directory structure

```text
convnext/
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
| `x5` | `atto`<br>`nano`<br>`pico`<br>`femto`<br>`atto-d2` | 224×224 |
| `x5` | `timm-femto-d1-in1k`<br>`timm-pico-d1-in1k`<br>`timm-nano-d1h-in1k` | 224×224 |
| `s100` / `s100p` / `s600` | `timm-femto-d1-in1k-s-int16-o1-20261103`<br>`timm-nano-d1h-in1k-s-int16-o1-20261103`<br>`timm-pico-d1-in1k-s-int16-o1-20261103`<br>`timm-atto-d2-s-int16-cpuptq-o1-20261104` | 224×224 |

X5 defaults to `atto`. Select an S-series variant explicitly with `--variant`.

Use the same target and variant for [download](model/README.md#preparation) and inference.

<a id="prerequisites"></a>
## Prerequisites

- On the board, use the Python environment with the matching `hbm_runtime`, NumPy, OpenCV and PyYAML. Install Pillow for center-crop variants.
- For host inspection with `--list-models` or `--dry-run`, install the dependencies from the repository root.

```bash
python3 -m venv .venv-convnext
source .venv-convnext/bin/activate
python3 -m pip install -r samples/vision/convnext/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

On an X5 with network access, run these commands from the repository root to classify `cheetah.JPEG`.

```bash
bash samples/vision/convnext/model/download.sh x5 atto
python3 samples/vision/convnext/runtime/python/main.py --target x5 --variant atto \
  --img-save-path convnext-result.jpg
```

<a id="expected-results"></a>
## Expected results

The command exits with code 0, prints the Top-5 class IDs, scores and labels, and saves `convnext-result.jpg` in the current directory. Omit `--img-save-path` for text output only.

The screenshot below shows a reference run from the X5 release: the demo
draws the top-1 label onto the bundled `cheetah.JPEG` (the visualization
written by `--img-save-path`); the recorded run returned class 293
`cheetah, chetah, Acinonyx jubatus` with score 0.8048811.

![Reference inference result on X5: the top-1 label drawn on the bundled
cheetah.JPEG, score 0.8048811](./test_data/inference.png)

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
