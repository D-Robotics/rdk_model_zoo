English | [简体中文](README_cn.md)

# SDDF Python runtime

<a id="overview"></a>
## Overview

Run the X5 graph once per image. The detector keeps one SDK session for repeated calls.

<a id="directory"></a>
## Directory

`main.py` orchestrates prediction, `cli.py` selects assets and draws boxes, `detect.py` implements the model. `run.sh` forwards arguments.

<a id="environment"></a>
## Environment

RDK X5, RDK OS ≥ 3.5, Python 3.10, NumPy, OpenCV, PyYAML and board-provided `hbm_runtime`. Prepare the [BIN](../../model/README.md) first.

<a id="usage"></a>
## Usage

From the repository root, prepare M before the second command and replace owl.jpg with your photo.

```bash
python3 samples/vision/sddf/runtime/python/main.py
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant m --image owl.jpg --output out
python3 samples/vision/sddf/runtime/python/main.py --list-models
```

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `x5` | Board |
| `--variant` | str | `s` | s, m, l |
| `--model` | Path | `None` | Custom BIN takes precedence |
| `--image` | Path | `None` | Defaults to bundled owl |
| `--threshold` | float | `0.001` | Sigmoid threshold in (0, 1) |
| `--show-score` | flag | false | Draw raw scores as percentages |
| `--output` | Path | `sddf-results` | Result directory |
| `--list-models` | bool | `false` | List releases and exit |
| `--dry-run` | bool | `false` | Host preprocessing only |

<a id="results"></a>
## Results

`detections.json` stores zero-based `cls`, `label`, raw `score` and pixel `xyxy`. `result.jpg` shows up to 20 detections after additional class-agnostic NMS at 0.5.

<a id="integration-example"></a>
## Python API

```python
import cv2
from samples.vision.sddf.runtime.python.detect import SDDFDetector

detector = SDDFDetector("samples/vision/sddf/model/sddf-s-sf-glu-bpu.bin")
image = cv2.imread("samples/vision/sddf/test_data/owl.jpg")
print(detector.predict(image)[:1])
```

<a id="stage-io"></a>
## Stages

`preprocess` centers BGR on a 640 × 640 canvas filled with 114, then packs full-range BT.601 NV12. `infer` returns logits (87 channels) and DFL bins (64 channels) at strides 8, 16, 32. `postprocess` decodes distances, restores original coordinates and runs class-wise NMS at 0.7. `predict` combines all three.

<a id="troubleshooting"></a>
## Troubleshooting

Use `--dry-run` to check image decoding. Verify the target and filename with `--list-models`. Run actual prediction using the board’s system interpreter.
