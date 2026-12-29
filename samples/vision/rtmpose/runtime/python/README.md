English | [简体中文](README_cn.md)

# RTMPose Python

<a id="overview"></a>
## Overview

`RTMPose.predict` estimates one hand, body or whole-body pose per call. The CLI reuses the model for every box in the image.

<a id="directory"></a>
## Directory

- `run.sh` forwards options to `main.py`, which opens and closes the model.
- `cli.py` parses boxes, prints JSON and draws the overlay.
- `pose.py` implements the three inference stages and `predict`.

<a id="environment"></a>
## Environment

- **Board** — Use Python 3.10, NumPy 1.23, OpenCV 4.6 and the RDK OS `hbm_runtime`. Choose an image with X5 DNN 1.24.5 or S UCP/DNN 3.13.6.
- **Packages** — Install missing dependencies with `python3 -m pip install numpy opencv-python`.
- **Host** — Listing and previews use the standard library. Inference requires the board SDK.

<a id="usage"></a>
## Run

Run from the repository root with `--model-path` and `--image`. By default the CLI detects the board and treats the whole frame as one region.

- **X5** — [Compile the BIN](../../conversion/README.md) and copy it to the path below.
- **S series** — [Download the HBM](../../model/README.md) and substitute the board ID and model path, for example `s100` and `$D/models/rtmpose_body_17_s100.hbm`.

### Check two boxes without inference

```bash
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --dry-run --bbox '[[48,390,245,905],[221,400,345,860]]'
```

### Print a full-frame prediction

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --image datasets/coco/assets/bus.jpg --model-path "$MODEL" --no-save
```

### Draw keypoints for one person

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | Detect board or select x5, s100, s100p, s600 |
| `--variant` | str | `body-17` | body-17, hand-21, wholebody-133 |
| `--model-path` | path | `null` | Required compiled file |
| `--image` | path | `null` | Required source image |
| `--bbox` | str | `null` | Full frame, xyxy CSV, nested JSON array or .json path |
| `--score-thres` | float | `0.3` | Draw scores ≥ threshold. Set the threshold in [0,1]. |
| `--output-dir` | path | `outputs` | Destination for pose.png |
| `--no-save` | flag | `false` | Print only |
| `--list-models` | flag | `false` | List supported target/variant profiles |
| `--dry-run` | flag | `false` | Check arguments without inference |

<a id="results"></a>
## Results

A successful run exits with code 0 and prints one `K × 3` JSON array per box, in input order. Errors return a nonzero exit code.

- **`x`, `y`** are source pixel coordinates, with no clipping at the image boundary.
- **`score`** is the smaller of the two raw SimCC peaks. It can be negative or exceed 1.
- **`pose.png`** shows yellow points at or above `--score-thres`. Drawing rounds to the nearest integer, with ties to even. The threshold leaves JSON unchanged.

<a id="integration-example"></a>
## Integration

Run in the repository root on X5 with the same files. Use one session per worker.

```python
import cv2
from pathlib import Path
from samples.vision.rtmpose.runtime.python.pose import RTMPose

path = Path.home() / 'rtmpose-work/build/compiled/rtmpose_body_17_x5.bin'
image = cv2.imread('datasets/coco/assets/bus.jpg')
roi = (48, 390, 245, 905)
model = RTMPose(path, 'x5', 'body-17')
try:
    print(model.predict(image, roi))
    inputs, geometry = model.preprocess(image, roi)
    outputs = model.infer(inputs)
    print(model.postprocess(outputs, geometry))
finally:
    model.close()
```

<a id="stage-io"></a>
## Stage I/O

1. **`preprocess`** fits the box to the model aspect ratio and expands it by 1.25 about its center. It samples uint8 HWC BGR with bilinear interpolation and black borders, returning NV12 and the inverse affine transform.
   - **NV12 layout** — X5 packs Y followed by UV. S-series graphs take separate Y `(1,H,W,1)` and UV `(1,H/2,W/2,2)` tensors.
2. **`infer`** reads `simcc_x` and `simcc_y` by name and applies SCALE to int16/int32 outputs. The returned float32 arrays drop any X5 trailing singleton and have shapes `(1,K,2W)` and `(1,K,2H)`.
3. **`postprocess`** takes the first maximum on each axis and divides its index by 2. It maps crop coordinates back to source pixels in float64 and returns float32 triples without softmax.

| Target | march | opset | NV12 | File |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="troubleshooting"></a>
## Troubleshooting

- **Missing model** — Check `--model-path` and use a local BIN or HBM.
- **Target or shape mismatch** — Check the board ID, file extension and `--variant`. On a host, specify the target for `--dry-run`.
- **Misplaced points** — Supply one tight box per subject in source pixel coordinates.
