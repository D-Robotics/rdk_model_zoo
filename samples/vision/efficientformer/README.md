English | [简体中文](README_cn.md)

# EfficientFormer image classification

<a id="overview"></a>
## Overview

EfficientFormer uses operator latency measurements to design a vision Transformer for mobile devices. Early blocks mix local features in 4D tensors. Later blocks switch to 3D sequences for global attention, limiting layout changes.

Use the Python sample to tag photos. It ranks 1,000 ImageNet classes and returns the Top-K class IDs, labels and scores.

[Paper](https://arxiv.org/abs/2206.01191) · [snap-research/EfficientFormer](https://github.com/snap-research/EfficientFormer)

![Latency profiling](./test_data/latency_profiling.png)

*Figure 2 of the paper compares operator latency on iPhone 12 with CoreML. Parentheses show ImageNet-1k Top-1 accuracy.*

![EfficientFormer architecture](./test_data/EfficientFormer_architecture.png)

*Architecture overview (Figure 3 of the paper): convolution stem as
patch embedding, 4D MetaBlocks with local pooling (stages 1–3i), then 3D
MetaBlocks with global MHSA (stages 3j–4), arranged in a
dimension-consistent manner.*

<a id="directory"></a>
## Directory structure

```text
efficientformer/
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
| `x5` | `l1`<br>`l3` | 224×224 |
| `x5` | `timm-l1-snap-dist-in1k`<br>`timm-l3-snap-dist-in1k` | 224×224 |
| `s100` / `s100p` / `s600` | `timm-l1-snap-dist-in1k-s-int16-o1-20261103`<br>`timm-l3-snap-dist-in1k-s-int16-o1-20261103` | 224×224 |

X5 defaults to `l3`. Select an S-series variant explicitly with `--variant`.

Use the same target and variant for [download](model/README.md#preparation) and inference.

<a id="prerequisites"></a>
## Prerequisites

- On the board, use the Python environment with the matching `hbm_runtime`, NumPy, OpenCV and PyYAML. Install Pillow for center-crop variants.
- For host inspection with `--list-models` or `--dry-run`, install the dependencies from the repository root.

```bash
python3 -m venv .venv-efficientformer
source .venv-efficientformer/bin/activate
python3 -m pip install -r samples/vision/efficientformer/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

On an X5 with network access, run these commands from the repository root to classify `bittern.JPEG`.

```bash
bash samples/vision/efficientformer/model/download.sh x5 l3
python3 samples/vision/efficientformer/runtime/python/main.py --target x5 --variant l3 \
  --img-save-path efficientformer-result.jpg
```

<a id="expected-results"></a>
## Expected results

The command exits with code 0, prints the Top-5 class IDs, scores and labels, and saves `efficientformer-result.jpg` in the current directory. Omit `--img-save-path` for text output only.

![Inference result](./test_data/inference.png)

*Reference inference result from the X5 release: the bundled
[bittern.JPEG](test_data/bittern.JPEG) ranks `bittern` first, followed by
partridge, European gallinule, bustard, and coucal.*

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
