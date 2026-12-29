English | [简体中文](README_cn.md)

# ViT image classification

<a id="overview"></a>
## Overview

Vision Transformer (ViT) splits an image into patches and uses self-attention to relate distant regions when identifying the main object. On S100, choose the Python entry that matches your label set.

- **CIFAR-10** uses `main.py` with the published INT8 or INT16 NV12 model and ten labels.
- **ImageNet-1k** uses [`imagenet.py`](runtime/python/imagenet.py) with TorchVision ViT-B/16, a normalized RGB featuremap and 1,000 labels.

[Paper](https://arxiv.org/abs/2010.11929) · [Original implementation](https://github.com/google-research/vision_transformer)

![ViT](test_data/readme_img/vitnet.png)

<a id="directory"></a>
## Directory structure

```text
vit/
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

| Target | Dataset | Python entry | Variant | Model input |
| --- | --- | --- | --- | --- |
| `s100` | CIFAR-10 | `main.py` | `int8` (default), `int16` | NV12 Y/UV 224×224 |
| `s100` | ImageNet-1k | `imagenet.py` | `tv-b16-imagenet1k-224-featuremap-int16-cpuptq-o1-20261105` | float32 RGB `[1,3,224,224]` |

Both entries process one image at a time. Follow the [ViT-B/16 guide](conversion/public-20261105.md) for the separate ImageNet download and command.

<a id="prerequisites"></a>
## Prerequisites

Use a full checkout and the board image’s Python environment with `hbm_runtime`, NumPy, OpenCV and PyYAML. Reserve space for the selected model and output image. Install `Pillow>=9.1` for ViT-B/16.

For host tools, install the dependencies from the repository root. Only model conversion needs OpenExplorer (OE).

```bash
# cwd: repository root
python3 -m venv .venv-vit
source .venv-vit/bin/activate
python3 -m pip install -r samples/vision/vit/requirements-host.txt
```

<a id="quickstart"></a>
## Quick start

On S100, run these commands from the repository root to download the model and classify the bundled image.

```bash
# cwd: repository root
bash samples/vision/vit/model/download.sh s100 int8
python3 samples/vision/vit/runtime/python/main.py --target s100 --variant int8 \
  --test-img samples/vision/vit/test_data/airplane_0000.png \
  --label-file samples/vision/vit/test_data/cifar10_classes.names --top-k 5 \
  --img-save-path vit-result.jpg
```

<a id="expected-results"></a>
## Expected results

On success the command exits with code 0, prints the Top-5 class IDs, softmax scores and labels, and saves `vit-result.jpg`. Omit `--img-save-path` for terminal output only.

For `airplane_0000.png`, look for `airplane` among the five CIFAR-10 predictions.

<a id="performance"></a>
## Performance data

See the [CIFAR-10 reference results](evaluator/README.md#reference-results) for ONNX and HBM Top-1 and Top-5 accuracy.

<a id="entry-points"></a>
## Entry points

- [Model files and downloads](model/README.md)
- [Python commands and API](runtime/python/README.md)
- [Export and quantization](conversion/README.md)
- [Datasets and evaluation](evaluator/README.md)

<a id="license"></a>
## License

The sample code follows the repository [Apache-2.0 license](../../../LICENSE). Check the original conversion notices and the upstream terms for each set of weights before redistribution. See the [TorchVision license](conversion/LICENSE-TorchVision-0.23.0).
