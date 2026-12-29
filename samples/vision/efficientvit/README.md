English | [简体中文](README_cn.md)

# EfficientViT image classification

<a id="overview"></a>
## Overview

EfficientViT (MSRA) reduces memory traffic in vision Transformers. Cascaded group attention splits channels across heads and feeds each head’s output into the next. Batch normalization allows operations to be fused for inference.

Use the Python sample to tag photos. It ranks 1,000 ImageNet classes and returns the Top-K class IDs, labels and scores.

[Paper](https://arxiv.org/abs/2305.07027) · [microsoft/Cream/EfficientViT](https://github.com/microsoft/Cream/tree/main/EfficientViT)

![Runtime profiling](./test_data/comparison_between_transformer_and_cnn.png)

*Runtime profiling (Figure 2 of the paper): memory-bound operations
(red labels) take a large share of Swin-T/DeiT-T latency — the overhead
EfficientViT targets.*

![MHSA proportion study](./test_data/mhsa_computation.jpg)

*MHSA proportion study (Figure 3 of the paper): top-1 accuracy of downscaled
Swin-T/DeiT-T baselines against the proportion of MHSA layers — thinning
MHSA alone does not by itself produce an efficient design, motivating
the cascaded group attention instead.*

![EfficientViT architecture](./test_data/efficientvit_msra_architecture.png)

*EfficientViT overview (Figure 6 of the paper): (a) the three-stage
network with overlap patch embedding, (b) the sandwich-layout block, and
(c) cascaded group attention with per-head cascading and concat
projection.*

<a id="directory"></a>
## Directory structure

```text
efficientvit/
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
| `x5` | `m5` | 224×224 |
| `x5` | `timm-m5-r224-in1k` | 224×224 |
| `s100` / `s100p` / `s600` | `timm-m5-r224-in1k-s-int16-o1-20261103` | 224×224 |

X5 defaults to `m5`. Select an S-series variant explicitly with `--variant`.

Use the same target and variant for [download](model/README.md#preparation) and inference.

<a id="prerequisites"></a>
## Prerequisites

- On the board, use the Python environment with the matching `hbm_runtime`, NumPy, OpenCV and PyYAML. Install Pillow for center-crop variants.
- For host inspection with `--list-models` or `--dry-run`, install the dependencies from the repository root.

```bash
python3 -m venv .venv-efficientvit
source .venv-efficientvit/bin/activate
python3 -m pip install -r samples/vision/efficientvit/requirements-host.txt
python3 -c "import cv2, numpy, yaml; print('host dependencies: ok')"
```

<a id="quickstart"></a>
## Quick start

On an X5 with network access, run these commands from the repository root to classify `hook.JPEG`.

```bash
bash samples/vision/efficientvit/model/download.sh x5 m5
python3 samples/vision/efficientvit/runtime/python/main.py --target x5 --variant m5 \
  --img-save-path efficientvit-result.jpg
```

<a id="expected-results"></a>
## Expected results

The command exits with code 0, prints the Top-5 class IDs, scores and labels, and saves `efficientvit-result.jpg` in the current directory. Omit `--img-save-path` for text output only.

![Inference result](./test_data/inference.png)

*Reference inference result from the X5 release: the bundled
[hook.JPEG](test_data/hook.JPEG) ranks `hook` first, followed by crane,
chain, seashore, and dock.*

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
