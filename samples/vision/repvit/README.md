English | [简体中文](README_cn.md)

# RepViT image classification

<a id="overview"></a>
## Overview

RepViT uses a mobile CNN to classify objects in images on edge devices. Each block mixes spatial information with a depthwise convolution, then combines channels with a 1×1 feed-forward network.

The Python sample ranks ImageNet-1k classes for a single image and can save the Top-5 labels on the image.

- **Paper**: [RepViT: Revisiting Mobile CNN From ViT Perspective](http://arxiv.org/abs/2307.09283)
- **Reference Implementation**: [THU-MIG/RepViT](https://github.com/THU-MIG/RepViT)

![RepViT](./test_data/RepViT_architecture.png)

Figure 3 of the paper shows the four stages. The orange blocks halve the spatial resolution. The green blocks add squeeze-and-excitation between the two mixers.

![RepViT DW](./test_data/RepViT_DW.png)

Figure 4 shows how structural reparameterization merges the parallel 3×3 and 1×1 depthwise branches into one 3×3 convolution for inference.

<a id="directory"></a>
## Directory structure

```text
repvit/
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
| `x5` | `m0_9` (default) | Packed NV12 224×224 | `.bin` |
| `x5` | `m1_0` | Packed NV12 224×224 | `.bin` |
| `x5` | `m1_1` | Packed NV12 224×224 | `.bin` |
| `x5` | `timm-m0-9-dist-450e-in1k` | Packed NV12 224×224 | `.bin` |
| `x5` | `timm-m1-0-dist-450e-in1k` | Packed NV12 224×224 | `.bin` |
| `x5` | `timm-m1-1-dist-450e-in1k` | Packed NV12 224×224 | `.bin` |
| `s100` / `s100p` / `s600` | `timm-m0-9-dist-450e-in1k-s-int16-o1-20261103` | NV12 Y/UV 224×224 | `.hbm` |
| `s100` / `s100p` / `s600` | `timm-m1-0-dist-450e-in1k-s-int16-o1-20261103` | NV12 Y/UV 224×224 | `.hbm` |
| `s100` / `s100p` / `s600` | `timm-m1-1-dist-450e-in1k-s-int16-o1-20261103` | NV12 Y/UV 224×224 | `.hbm` |

For S-series boards, specify both `--target` and the full `--variant` from the table. See [model preparation](model/README.md#preparation) for commands.

<a id="prerequisites"></a>
## Prerequisites

Use a full checkout and the board image’s Python environment with `hbm_runtime`, NumPy, OpenCV and PyYAML. Reserve space for the selected model and output image. Install `Pillow>=9.1` for timm variants.

For host tools, install the dependencies from the repository root. Only model conversion needs OpenExplorer (OE).

```bash
# cwd: repository root
python3 -m venv .venv-repvit
source .venv-repvit/bin/activate
python3 -m pip install -r samples/vision/repvit/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

On X5, run these commands from the repository root to download the model and classify the bundled image.

```bash
# cwd: repository root
bash samples/vision/repvit/model/download.sh x5 m0_9
python3 samples/vision/repvit/runtime/python/main.py \
  --target x5 --variant m0_9 \
  --test-img samples/vision/repvit/test_data/yurt.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names \
  --img-save-path repvit-result.jpg
```

<a id="expected-results"></a>
## Expected results

On success the command exits with code 0, prints the Top-5 class IDs, softmax scores and labels, and saves `repvit-result.jpg`. Omit `--img-save-path` for terminal output only.

The X5 release example for `yurt.JPEG` ranks class 915 (yurt) first.

![X5 Top-5 — 915 (yurt)](./test_data/inference.png)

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
