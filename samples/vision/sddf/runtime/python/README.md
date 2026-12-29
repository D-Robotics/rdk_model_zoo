English | [简体中文](README_cn.md)

# SDDF Python inference

<a id="overview"></a>
## Overview

`SDDFDetector` takes one BGR image and returns scored boxes in source pixels. Reuse the detector across images to load the X5 graph only once.

<a id="directory"></a>
## Directory

- [main.py](main.py) runs the selected mode. [run.sh](run.sh) forwards CLI arguments.
- [cli.py](cli.py) selects the BIN, reads the image and saves detections.
- [detect.py](detect.py) implements preprocessing, BPU inference and box decoding.

<a id="environment"></a>
## Environment

Use RDK X5 with RDK OS ≥ 3.5.0, system Python 3.10 and the board's `hbm_runtime`. Install the Python dependencies and [download the S model](../../model/README.md) from the repository root.

```bash
sudo apt install python3-numpy python3-opencv python3-yaml
bash samples/vision/sddf/model/download.sh --target x5 --variant s
```

<a id="usage"></a>
## Usage

Run the bundled owl image from the repository root. The last two commands also work on a host with OpenCV and NumPy.

```bash
python3 samples/vision/sddf/runtime/python/main.py
python3 samples/vision/sddf/runtime/python/main.py --list-models
bash samples/vision/sddf/runtime/python/run.sh --dry-run
```

To run M on your own image, replace `owl.jpg` with its path.

```bash
bash samples/vision/sddf/model/download.sh --target x5 --variant m
python3 samples/vision/sddf/runtime/python/main.py --target x5 --variant m --image owl.jpg --output out
```

<a id="parameters"></a>
## Parameters

| Argument | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `x5` | RDK X5 |
| `--variant` | str | `s` | Model size (`s`, `m`, `l`) |
| `--model` | Path | `None` | Use a local BIN in place of the selected release |
| `--image` | Path | `None` | Image file, defaults to `test_data/owl.jpg` |
| `--threshold` | float | `0.001` | Keep sigmoid scores above this value in (0, 1) |
| `--show-score` | flag | `false` | Draw scores as percentages |
| `--output` | Path | `sddf-results` | Output directory |
| `--list-models` | flag | `false` | List release files and hashes, then exit |
| `--dry-run` | flag | `false` | Decode and pack the image without inference |

<a id="results"></a>
## Results

Single-image inference exits with code 0 on success and writes two files under `--output`.

- `detections.json` stores the class ID (`cls`, 0–86), `label`, sigmoid `score` and `xyxy` corners in source pixels for each retained box.
- `result.jpg` shows up to 20 boxes after an additional class-agnostic NMS pass at IoU 0.5. Use `--show-score` for percentages or `--threshold 0.01` to filter weak detections.

<a id="integration-example"></a>
## Python API

After downloading S, run this example from the repository root. The second call shows how to access intermediate tensors for the same image.

```python
import cv2
from samples.vision.sddf.runtime.python.detect import SDDFDetector

detector = SDDFDetector("samples/vision/sddf/model/sddf-s-sf-glu-bpu.bin")
image = cv2.imread("samples/vision/sddf/test_data/owl.jpg")
print(detector.predict(image)[:1])

nv12, geometry = detector.preprocess(image)
heads = detector.infer(nv12)
print(detector.postprocess(heads, geometry)[:1])
```

<a id="stage-io"></a>
## Stage inputs and outputs

### 1. `preprocess`

- Center the resized uint8 BGR image `(H, W, 3)` on a 640 × 640 canvas padded with 114.
- The method returns full-range BT.601 NV12 (uint8, `(614400,)`) and `(W, H, resized_width, resized_height, left, top)` in pixels.

### 2. `infer`

- Bind NV12 to `images`. At strides `S = 8, 16, 32` the graph returns float32 `logits_S` (87 channels) and `dist_S` (64 channels).
- Each head has shape `(1, C, N, N)` or `(1, N, N, C)` with `N = 640 // S`.

### 3. `postprocess`

- Decode four 16-bin DFL distances, restore source coordinates and apply per-class NMS at IoU 0.7.
- The method returns up to 300 dictionaries with `cls`, `score` and `xyxy` (left, top, right, bottom), or `[]`. The CLI adds `label`.

<a id="troubleshooting"></a>
## Troubleshooting

- Missing BIN or hash mismatch · Check `--list-models` and download the matching variant.
- Image error · Run `--dry-run --image owl.jpg` with your input path. Expect `614400 bytes | 87 classes`.
- Board or SDK error · Use system Python on the X5 for prediction.
