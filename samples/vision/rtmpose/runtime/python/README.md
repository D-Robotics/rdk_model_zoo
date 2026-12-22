English | [简体中文](README_cn.md)

# RTMPose Python

<a id="overview"></a>
## Overview

Estimate one hand, person or whole body per call to `RTMPose.predict`.

<a id="directory"></a>
## Directory

`main.py` owns the session lifetime, `cli.py` parses boxes and renders points, `pose.py` implements stages. `run.sh` forwards arguments.

<a id="environment"></a>
## Environment

Python 3.10, NumPy 1.23, OpenCV 4.6 and image-provided `hbm_runtime`. Use X5 DNN 1.24.5 or S UCP/DNN 3.13.6 with a compatible RDK OS image. Install missing packages with `python3 -m pip install numpy opencv-python`. SDK access is board-only. Listing and previews use the standard library.

<a id="usage"></a>
## Usage

From the repository root use [manual preparation](../../model/README.md) and copy the X5 body graph to the path below. There is no zero-argument model selection. With required files only, defaults use auto detection and the full image.

On S boards, follow the [download instructions](../../model/README.md), replace `x5` with the actual target and use the matching HBM file.

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --image datasets/coco/assets/bus.jpg --model-path "$MODEL" --no-save
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --dry-run --bbox '[[48,390,245,905],[221,400,345,860]]'
```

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
| `--score-thres` | float | `0.3` | Draw peaks ≥ threshold in [0,1] |
| `--output-dir` | path | `outputs` | Destination for pose.png |
| `--no-save` | flag | `false` | Print only |
| `--list-models` | flag | `false` | List local build profiles |
| `--dry-run` | flag | `false` | Check arguments without inference |

<a id="results"></a>
## Results

Exit 0 prints JSON in box order, one `K × 3` array per ROI. The columns are unclipped source pixels x, y and the smaller of the two raw maxima. Scores can be negative or above one. The threshold only controls the yellow points in `pose.png`. Rendering rounds to nearest integer with ties to even. Errors exit nonzero.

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

Each uint8 HWC BGR region expands by 1.25 about its center, preserving the target ratio with bilinear sampling and black padding. `preprocess` returns owned NV12 bytes and inverse affine geometry. X5 packs Y then UV. S uses Y [1,H,W,1] and UV [1,H/2,W/2,2]. `infer` validates named heads, applies SCALE to signed 16/32-bit data and returns owned float32 logits. X5 may append a singleton dimension. `postprocess` takes the first argmax, divides by two and applies the inverse in float64 before casting to float32. No softmax.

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

For a missing file check `--model-path`. For target or shape errors verify board identity, variant and suffix. A host preview requires a concrete target. Use a tight ROI for each subject.
