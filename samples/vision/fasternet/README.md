English | [简体中文](README_cn.md)

# FasterNet image classification

<a id="overview"></a>
## Overview

FasterNet targets image recognition on devices with limited memory bandwidth. Its partial convolution (PConv) applies a 3×3 filter to a subset of channels and leaves the others untouched. Two pointwise convolutions then mix information across channels.

- **Task** — Classify one image in Python and return the top K predictions from 1,000 ImageNet classes.
- **Sources** — [FasterNet paper](https://arxiv.org/abs/2303.03667)

![CPU throughput and latency in the FasterNet paper, Fig. 2](./test_data/FLOPs%20of%20Nets.png)

*CPU throughput and latency in the FasterNet paper, Fig. 2*

![Four-stage FasterNet architecture and PConv block, Fig. 4](./test_data/FasterNet_architecture.png)

*Four-stage FasterNet architecture and PConv block, Fig. 4*

<a id="directory"></a>
## Directory structure

```text
fasternet/
├── conversion/  # Export and quantization configuration
├── evaluator/  # Evaluation methods and reference results
├── model/  # Model files and download scripts
├── runtime/python/  # Python inference
├── test_data/  # Example inputs
├── tests/  # Automated tests
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
└── requirements-host.txt  # Python dependencies
```

<a id="support-matrix"></a>
## Support matrix

| Board (`--target`) | Variants (`--variant`) | Runtime | Model input |
| --- | --- | --- | --- |
| `x5` | `s`, `t0`, `t1`, `t2` | Python | 224×224 packed NV12 |
| `x5` | `timm-t0-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-t1-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-t2-in1k` | Python | 224×224 packed NV12 |
| `x5` | `timm-s-in1k` | Python | 224×224 packed NV12 |
| `s100` / `s100p` / `s600` | `timm-s-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-t0-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-t1-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |
| `s100` / `s100p` / `s600` | `timm-t2-in1k-s-int16-o1-20261103` | Python | 224×224 split NV12 |

X5 defaults to `s`. For S-series boards, specify the full variant name when [downloading the model](model/README.md#preparation) and running inference.

<a id="prerequisites"></a>
## Prerequisites

- Use the Python 3 environment on the target board with its matching `hbm_runtime`, NumPy, OpenCV and PyYAML. The `timm-` variants also require Pillow.
- Download the model from the release server or copy it to the [expected path](model/README.md#local-paths) on the board.

For host-side model selection, run these commands from the repository root.

```bash
python3 -m venv .venv-fasternet
source .venv-fasternet/bin/activate
python3 -m pip install -r samples/vision/fasternet/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

From the repository root on X5, download `s` and classify the bundled `drake.JPEG`.

```bash
bash samples/vision/fasternet/model/download.sh x5 s
python3 samples/vision/fasternet/runtime/python/main.py --target x5 --variant s \
  --img-save-path fasternet-result.jpg
```

<a id="expected-results"></a>
## Expected results

The downloader prints the file path and SHA-256. Inference exits with code 0, prints the top five class IDs, labels and scores, and saves `fasternet-result.jpg`. Omit `--img-save-path` for terminal output only.

In the X5 release example below, the highest-ranked class is 97 (drake).

![X5 Top-5 predictions · drake.JPEG](./test_data/inference.png)

<a id="performance"></a>
## Performance

See the [X5 reference results](evaluator/README.md#reference-results) for Top-1 accuracy, latency, FPS and measurement conditions.

<a id="entry-points"></a>
## Entry points

- [Download models and check SHA-256 digests](model/README.md)
- [Run the Python CLI or call `predict`](runtime/python/README.md)
- [Export ONNX models, calibrate and compile](conversion/README.md)
- [Evaluate on ImageNet and interpret metrics](evaluator/README.md)

<a id="license"></a>
## License

The sample code follows the repository [Apache-2.0 license](../../../LICENSE). Check the original notices in the conversion YAML files and the upstream terms for each model and its weights before redistribution.
