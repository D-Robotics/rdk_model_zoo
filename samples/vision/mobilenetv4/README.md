English | [简体中文](README_cn.md)

# MobileNetV4 image classification

<a id="overview"></a>
## Overview

MobileNetV4 uses a Universal Inverted Bottleneck (UIB) for mobile image classification. Switching its two optional depthwise convolutions on or off produces inverted bottleneck, ConvNeXt, FFN, or ExtraDW blocks.

The paper also describes mobile multi-query attention for hybrid models. This sample uses the convolutional variants.

- **Model variants** include Conv-Small, Conv-Medium and Conv-Large (timm checkpoints, INT8).
- **Output** includes the Top-K ImageNet-1k class IDs, labels, and confidence scores.
- **Python** runs on X5, S100, S100P, and S600.
- **Sources** include [timm/models/mobilenetv3.py](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/mobilenetv3.py) · [MobileNetV4 -- Universal Models for the Mobile Ecosystem](https://arxiv.org/abs/2404.10518)

![MobileNetV4 UIB blocks](./test_data/MobileNetV4_architecture.png)

*Universal Inverted Bottleneck blocks (Fig. 4 of the paper): the UIB
block with two optional
depthwise layers, its Extra-DW / Inverted Bottleneck / ConvNeXt / FFN
instantiations, and the alternative fused IB.*

<a id="directory"></a>
## Directory structure

```text
mobilenetv4/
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

The table lists the models published for this sample; `—` marks an
unpublished combination.

| Model | Input | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| MobileNetV4-conv-small | 224x224 | ✓ | ✓ | ✓ | ✓ |
| MobileNetV4-conv-medium | 224x224 | ✓ | ✓ | ✓ | ✓ |
| MobileNetV4-conv-large | 256x256 | ✓ | ✓ | ✓ | ✓ |

Runtime coverage: the Python CLI serves every combination in the table with
`--target auto|x5|s100|s100p|s600` and `--variant small|medium|large`
(default `small`). X5 publishes
`mobilenetv4_conv_<size>_bayese_<input>_nv12.bin`; the S series publishes
`mobilenetv4_conv_<size>_nashe/nashm/nashp_<input>_nv12.hbm` under `s100/`,
`s100p/` and `s600/`.

<a id="prerequisites"></a>
## Prerequisites

Board Python execution needs the board image's matching `hbm_runtime`,
NumPy, OpenCV-Python, and Pillow (the published models expect an antialiased
bicubic shorter-edge resize, which Pillow performs); the SDK is imported only
when a model executes
(`--help`, `--list-models`, `--dry-run` need no SDK).
Manifest reading also needs PyYAML. On a development host, install the
user-space dependencies from `requirements-host.txt`:

```bash
# cwd: repository root — output: "host dependencies: ok"
python3 -m venv .venv-mobilenetv4
source .venv-mobilenetv4/bin/activate
python3 -m pip install -r samples/vision/mobilenetv4/requirements-host.txt
python3 -c "import cv2, numpy, yaml, PIL; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

One complete path on an X5 board, commands run from the repository root.
Prerequisite: the board image with `hbm_runtime` and network access to the
manifest's model server.

```bash
# 1. Prepare the artifact (input: manifest row x5:mobilenetv4:mobilenetv4_conv_small_bayese_224x224_nv12.bin)
#    output: samples/vision/mobilenetv4/model/mobilenetv4_conv_small_bayese_224x224_nv12.bin
#    output: downloader exits 0 and prints the observed digest
bash samples/vision/mobilenetv4/model/download.sh x5 small

# 2. Run classification (input: the artifact above plus the bundled test image)
#    output: Top-5 class ids, scores, labels on stdout
#    output: exit code 0 and a printed Top-5 list
python3 samples/vision/mobilenetv4/runtime/python/main.py \
  --target x5 \
  --asset-id x5:mobilenetv4:mobilenetv4_conv_small_bayese_224x224_nv12.bin \
  --model-path samples/vision/mobilenetv4/model/mobilenetv4_conv_small_bayese_224x224_nv12.bin \
  --test-img samples/vision/mobilenetv4/test_data/great_grey_owl.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

For S100, S100P and S600 use the matching `s:` reference (see `--list-models`) and the
same root `datasets/imagenet/` labels. Full commands:
[runtime/python/README.md](runtime/python/README.md).

<a id="expected-results"></a>
## Expected results

A successful Python run prints the Top-K class IDs, scores, and labels (default 5) and exits with code 0. Use `--img-save-path` to save an annotated image.

The following Top-1 predictions apply to every board and variant in the [support matrix](#support-matrix) with a published model.

- `great_grey_owl.JPEG` ranks class 24 (`great grey owl`) first.
- `zebra_cls.jpg` ranks class 340 (`zebra`) first.

![Inference result](./test_data/inference.png)

*Reference inference result of the Small model on an RDK X5, written with
`--img-save-path`: the bundled
[great_grey_owl.JPEG](test_data/great_grey_owl.JPEG) ranks `great grey owl`
first (score 0.957), followed by vulture, cheetah, lynx, and prairie chicken.*

<a id="performance"></a>
## Performance data

See the [reference results](evaluator/README.md#reference-results) for parameter counts, ImageNetV2 Top-1 and Top-5 accuracy, inference latency, and throughput by board and variant.

<a id="entry-points"></a>
## Entry points

- Model preparation: [model/README.md](model/README.md)
- Python runtime: [runtime/python/README.md](runtime/python/README.md)
- Conversion: [conversion/README.md](conversion/README.md)
- Evaluation: [evaluator/README.md](evaluator/README.md)

<a id="license"></a>
## License

Sample code follows the repository’s [Apache-2.0 License](../../../LICENSE). Check the [upstream license terms](#overview) before redistributing models or weights listed in the platform release manifests.
