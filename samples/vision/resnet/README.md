English | [简体中文](README_cn.md)

# ResNet image classification

<a id="overview"></a>
## Overview

ResNet classifies images using residual blocks. Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun introduced shortcut connections that let each block learn a correction to its input, making deep networks easier to train.

ResNet-18 and ResNet-34 use two 3×3 convolutions per block. The deeper models use 1×1 → 3×3 → 1×1 bottlenecks. All five variants use timm `a1_in1k` weights trained with the A1 recipe from *ResNet strikes back*.

- **Model variants** include ResNet-18, ResNet-34, ResNet-50, ResNet-101 and ResNet-152 (timm checkpoints, INT8).
- **Output** includes the Top-K ImageNet-1k class IDs, labels, and confidence scores.
- **Python** runs on X5, S100, S100P, and S600. **C++** runs on S100, S100P, and S600.
- **Sources** include [timm/models/resnet](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/resnet.py) · [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) · [ResNet strikes back](https://arxiv.org/abs/2110.00476)

![ResNet residual blocks](./test_data/ResNet_architecture.png)

*The residual building block of ResNet-18/34 (left, two 3×3
convolutions) and the bottleneck building block of ResNet-50/101/152
(right, 1×1 → 3×3 → 1×1), Figure 5 of the ResNet paper.*

<a id="directory"></a>
## Directory structure

```text
resnet/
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
unpublished combination. All published artifacts are INT8 ImageNet-1k
classifiers at 224x224.

| Model | Input | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| ResNet-18 | 224x224 | ✓ | ✓ | ✓ | ✓ |
| ResNet-34 | 224x224 | ✓ | ✓ | ✓ | ✓ |
| ResNet-50 | 224x224 | ✓ | ✓ | ✓ | ✓ |
| ResNet-101 | 224x224 | ✓ | ✓ | ✓ | ✓ |
| ResNet-152 | 224x224 | ✓ | ✓ | ✓ | ✓ |

Runtime coverage:

- Python serves every combination in the table. `--target auto|x5|s100|s100p|s600`
  resolves the matching manifest artifact (`--list-models` prints the exact
  references): X5 publishes `resnet<size>_bayese_224x224_nv12.bin`; the S
  series publishes `resnet<size>_nashe/nashm/nashp_224x224_nv12.hbm` under
  `s100/`, `s100p/` and `s600/`. The default variant is ResNet-18.
- C++ ([runtime/cpp](runtime/cpp/README.md)) serves the same five variants on
  S100, S100P and S600 only (`VARIANT=18|34|50|101|152`, default 18).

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
python3 -m venv .venv-resnet
source .venv-resnet/bin/activate
python3 -m pip install -r samples/vision/resnet/requirements-host.txt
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
# 1. Prepare the artifact (input: manifest row x5:resnet:resnet18_bayese_224x224_nv12.bin)
#    output: samples/vision/resnet/model/resnet18_bayese_224x224_nv12.bin
#    output: downloader exits 0 and prints the observed digest
bash samples/vision/resnet/model/download.sh x5 18

# 2. Run classification (input: the artifact above plus the bundled test image)
#    output: Top-5 class ids, scores, labels on stdout
#    output: exit code 0 and a printed Top-5 list
python3 samples/vision/resnet/runtime/python/main.py \
  --target x5 \
  --asset-id x5:resnet:resnet18_bayese_224x224_nv12.bin \
  --model-path samples/vision/resnet/model/resnet18_bayese_224x224_nv12.bin \
  --test-img samples/vision/resnet/test_data/white_wolf.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

For S100, S100P and S600 use the matching `s:` reference (see `--list-models`) and the
same root `datasets/imagenet/` labels. Full commands:
[runtime/python/README.md](runtime/python/README.md).
For the C++ flow (S100, S100P, S600) use `bash samples/vision/resnet/runtime/cpp/run.sh`.

<a id="expected-results"></a>
## Expected results

A successful Python run prints the Top-K class IDs, scores, and labels (default 5) and exits with code 0. Use `--img-save-path` to save an annotated image.

The following Top-1 predictions apply to every board and variant in the [support matrix](#support-matrix) with a published model.

- `white_wolf.JPEG` ranks class 270 (`white wolf`) first.
- `zebra_cls.jpg` ranks class 340 (`zebra`) first.

![Inference result](./test_data/inference.png)

*Reference inference result of the ResNet-18 model on an RDK X5, written with
`--img-save-path`: the bundled
[white_wolf.JPEG](test_data/white_wolf.JPEG) ranks `white wolf` first (score 0.998), followed by timber wolf, ice bear, Arctic fox, and Samoyed.*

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
