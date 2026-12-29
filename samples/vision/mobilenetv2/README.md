English | [简体中文](README_cn.md)

# MobileNetV2 image classification

<a id="overview"></a>
## Overview

MobileNetV2 uses inverted residual blocks for lightweight image classification. Each block expands the channels with a 1×1 convolution, filters them with a 3×3 depthwise convolution, then projects them back through a linear 1×1 bottleneck.

The linear projection preserves information that ReLU could discard in a narrow layer. Stride-2 blocks omit the shortcut.

- **Model variants** include MobileNetV2-100 and MobileNetV2-140 (timm checkpoints, INT8).
- **Output** includes the Top-K ImageNet-1k class IDs, labels, and confidence scores.
- **Python** runs on X5, S100, S100P, and S600. **C++** runs on S100, S100P, and S600.
- **Sources** include [timm/models/efficientnet.py](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/efficientnet.py) · [MobileNetV2: Inverted Residuals and Linear Bottlenecks](https://arxiv.org/abs/1801.04381)

![MobileNetV2 architecture](./test_data/mobilenetv2_architecture.png)

*Inverted residual blocks: the stride-1 block (left) keeps the additive shortcut; the
stride-2 block (right) downsamples without it, and only the final 1×1
projection is linear.*

The figure below shows the paper's block evolution (`test_data/seperated_conv.png`):

![Evolution of separable convolution blocks](./test_data/seperated_conv.png)

*Figure 2 of the MobileNetV2 paper: from a regular convolution (a) to a
separable block (b), a separable block with linear bottleneck (c), and a
bottleneck with expansion layer (d); hatched layers carry no
non-linearity.*

<a id="directory"></a>
## Directory structure

```text
mobilenetv2/
├── conversion/  # Export and quantization configuration
├── evaluator/  # Evaluation commands and metrics
├── model/  # Model files and download scripts
├── runtime/  # Python and native inference implementations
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
| MobileNetV2 (1.00) | 224x224 | ✓ | ✓ | ✓ | ✓ |
| MobileNetV2 (1.40) | 224x224 | ✓ | ✓ | ✓ | ✓ |

Runtime coverage:

- Python serves every combination in the table: `--target auto|x5|s100|s100p|s600`
  with `--variant 100|140` (default 100). X5 publishes
  `mobilenetv2_<width>_bayese_224x224_nv12.bin`; the S series publishes
  `mobilenetv2_<width>_nashe/nashm/nashp_224x224_nv12.hbm` under `s100/`,
  `s100p/` and `s600/`.
- C++ ([runtime/cpp](runtime/cpp/README.md)) serves both variants on S100,
  S100P and S600 only (`VARIANT=100|140`, default 100).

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
python3 -m venv .venv-mobilenetv2
source .venv-mobilenetv2/bin/activate
python3 -m pip install -r samples/vision/mobilenetv2/requirements-host.txt
python3 -c "import cv2, numpy, yaml, PIL; print('host dependencies: ok')"
```

The C++ build requires CMake, a C++17 compiler, OpenCV and `fmt` development packages, and the board SDK’s DNN and UCP headers and libraries.
For cross-compilation, pass `-DRDK_TARGET=s100`, `-DRDK_TARGET=s100p`, or `-DRDK_TARGET=s600` as described in the [C++ build guide](runtime/cpp/README.md#build).

<a id="quickstart"></a>
## Quick start

One complete path on an X5 board, commands run from the repository root.
Prerequisite: the board image with `hbm_runtime` and network access to the
manifest's model server.

```bash
# 1. Prepare the artifact (input: manifest row x5:mobilenetv2:mobilenetv2_100_bayese_224x224_nv12.bin)
#    output: samples/vision/mobilenetv2/model/mobilenetv2_100_bayese_224x224_nv12.bin
#    output: downloader exits 0 and prints the observed digest
bash samples/vision/mobilenetv2/model/download.sh x5 100

# 2. Run classification (input: the artifact above plus the bundled test image)
#    output: Top-5 class ids, scores, labels on stdout
#    output: exit code 0 and a printed Top-5 list
python3 samples/vision/mobilenetv2/runtime/python/main.py \
  --target x5 \
  --asset-id x5:mobilenetv2:mobilenetv2_100_bayese_224x224_nv12.bin \
  --model-path samples/vision/mobilenetv2/model/mobilenetv2_100_bayese_224x224_nv12.bin \
  --test-img samples/vision/mobilenetv2/test_data/Scottish_deerhound.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

For S100, S100P and S600 use the matching `s:` reference (see `--list-models`) and the
same root `datasets/imagenet/` labels. Full commands:
[runtime/python/README.md](runtime/python/README.md).
For the C++ flow (S100, S100P, S600) use `bash samples/vision/mobilenetv2/runtime/cpp/run.sh`.

<a id="expected-results"></a>
## Expected results

A successful Python run prints the Top-K class IDs, scores, and labels (default 5) and exits with code 0. Use `--img-save-path` to save an annotated image.

The following Top-1 predictions apply to every board and variant in the [support matrix](#support-matrix) with a published model.

- `Scottish_deerhound.JPEG` ranks class 177 (`Scottish deerhound`) first.
- `zebra_cls.jpg` ranks class 340 (`zebra`) first.

![Inference result](./test_data/inference.png)

*Reference inference result of the MobileNetV2-100 model on an RDK X5, written with
`--img-save-path`: the bundled
[Scottish_deerhound.JPEG](test_data/Scottish_deerhound.JPEG) ranks `Scottish deerhound` first (score 0.930), followed by Irish wolfhound, Afghan hound, Bouvier des Flandres, and hyena.*

<a id="performance"></a>
## Performance data

See the [reference results](evaluator/README.md#reference-results) for parameter counts, ImageNetV2 Top-1 and Top-5 accuracy, inference latency, and throughput by board and variant.

<a id="entry-points"></a>
## Entry points

- Model preparation: [model/README.md](model/README.md)
- Python runtime: [runtime/python/README.md](runtime/python/README.md)
- Conversion: [conversion/README.md](conversion/README.md)
- Evaluation: [evaluator/README.md](evaluator/README.md)
- C++ runtime (S100/S100P/S600): [runtime/cpp/README.md](runtime/cpp/README.md)

<a id="license"></a>
## License

Sample code follows the repository’s [Apache-2.0 License](../../../LICENSE). Check the [upstream license terms](#overview) before redistributing models or weights listed in the platform release manifests.
