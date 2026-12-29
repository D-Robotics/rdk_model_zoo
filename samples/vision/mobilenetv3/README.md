English | [简体中文](README_cn.md)

# MobileNetV3 image classification

<a id="overview"></a>
## Overview

MobileNetV3 uses neural architecture search and NetAdapt to select efficient blocks for image classification on mobile devices. Squeeze-and-excitation (SE) adjusts channel weights inside each inverted residual block, while h-swish keeps activation costs low.

- **Model variants** include MobileNetV3-Large-100 and MobileNetV3-Small-100 (timm checkpoints, INT16 activations with INT8 weights).
- **Output** includes the Top-K ImageNet-1k class IDs, labels, and confidence scores.
- **Python** runs on S100, S100P, and S600.
- **Sources** include [timm/models/mobilenetv3.py](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/mobilenetv3.py) · [Searching for MobileNetV3](https://arxiv.org/abs/1905.02244)

![MobileNetV3 block](./test_data/MobileNetV3_architecture.png)

*MobileNetV3 block (Figure 4 of the paper): the inverted residual block with
squeeze-and-excite applied on the residual path — after the NL depthwise
3×3, a global pool plus FC-ReLU / FC-hard-sigmoid gate modulates the
expanded channels, and the gated result passes through the final NL 1×1
projection (the non-linearity is chosen per layer).*

<a id="directory"></a>
## Directory structure

```text
mobilenetv3/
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
| MobileNetV3-Large | 224x224 | — | ✓ | ✓ | ✓ |
| MobileNetV3-Small | 224x224 | — | ✓ | ✓ | ✓ |

Runtime coverage: the Python CLI serves every published combination with
`--target auto|s100|s100p|s600` and `--variant large|small` (default
`large`). The S series publishes
`mobilenetv3_<block>_100_nashe/nashm/nashp_224x224_nv12.hbm` under `s100/`,
`s100p/` and `s600/`.

<a id="prerequisites"></a>
## Prerequisites

Board Python execution needs the board image's matching `hbm_runtime`,
NumPy, OpenCV-Python, and Pillow (the published models expect an antialiased
bicubic shorter-edge resize, which Pillow performs); the SDK is imported only
when a model executes
(`--help`, `--list-models`, `--dry-run`, and host tests need no SDK).
Manifest reading also needs PyYAML. On a development host, install the
user-space dependencies from `requirements-host.txt`:

```bash
# cwd: repository root — success: "host dependencies: ok"
python3 -m venv .venv-mobilenetv3
source .venv-mobilenetv3/bin/activate
python3 -m pip install -r samples/vision/mobilenetv3/requirements-host.txt
python3 -c "import cv2, numpy, yaml, PIL; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

One complete path on an S100 board, commands run from the repository root.
Prerequisite: the board image with `hbm_runtime` and network access to the
manifest's model server.

```bash
# 1. Prepare the artifact (input: manifest row s:mobilenetv3:s100/mobilenetv3_large_100_nashe_224x224_nv12.hbm)
#    output: samples/vision/mobilenetv3/model/s100/mobilenetv3_large_100_nashe_224x224_nv12.hbm
#    success: downloader exits 0 and prints the observed digest
bash samples/vision/mobilenetv3/model/download.sh s100 large

# 2. Run classification (input: the artifact above plus the bundled test image)
#    output: Top-5 class ids, scores, labels on stdout
#    success: exit code 0 and a printed Top-5 list
python3 samples/vision/mobilenetv3/runtime/python/main.py \
  --target s100 \
  --asset-id s:mobilenetv3:s100/mobilenetv3_large_100_nashe_224x224_nv12.hbm \
  --model-path samples/vision/mobilenetv3/model/s100/mobilenetv3_large_100_nashe_224x224_nv12.hbm \
  --test-img samples/vision/mobilenetv3/test_data/kit_fox.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

For S100P and S600 use the matching `s:` reference (see `--list-models`) and the
same root `datasets/imagenet/` labels. Full commands:
[runtime/python/README.md](runtime/python/README.md).

<a id="expected-results"></a>
## Expected results

A successful Python run prints the Top-K class IDs, scores, and labels (default 5) and exits with code 0. Use `--img-save-path` to save an annotated image.

The following Top-1 predictions apply to every board and variant in the [support matrix](#support-matrix) with a published model.

- `kit_fox.JPEG` ranks class 278 (`kit fox`) first.
- `zebra_cls.jpg` ranks class 340 (`zebra`) first.

![Inference result](./test_data/inference.png)

*Reference inference result of the MobileNetV3-large model on an RDK S100, written with
`--img-save-path`: the bundled
[kit_fox.JPEG](test_data/kit_fox.JPEG) ranks `kit fox` first (score 0.855), followed by red fox, dingo, grey fox, and lion.*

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
