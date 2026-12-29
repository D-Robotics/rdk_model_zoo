English | [简体中文](README_cn.md)

# Python inference

<a id="overview"></a>
## Overview

Use `HandPipeline.predict()` to get 21 landmarks per hand for gesture recognition, XR/AR interaction or robot teleoperation.

`PalmDetector` locates and orients each hand. `HandLandmark` reads the aligned crop and predicts 2D image points, relative depth and handedness.

- **Source** — [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- **Python** — RDK X5, S100, S100P and S600, plus host ONNX evaluation
- **C++** — [Native runtime](../cpp/README.md) on the same four boards

<a id="directory"></a>
## Files

- `run.sh` passes options to `main.py`, which loads one image and closes the pipeline after prediction.
- `cli.py` validates arguments and writes JSON.
- `pipeline.py` implements both stages and their coordinate transforms.

<a id="environment"></a>
## Environment

Use the RDK Ubuntu 22.04 or 24.04 image with Python 3.10+, NumPy, OpenCV 4 and the board’s `hbm_runtime`. Install missing Python dependencies with the system package manager.

```bash
sudo apt install python3-numpy python3-opencv python3-yaml
python3 -c "import cv2, numpy, hbm_runtime"
```

<a id="usage"></a>
## Usage

From the repository root on X5, [download both graphs](../../model/README.md) and the photo.

For a [local build](../../conversion/README.md), use your own model files and image. On S-series boards, change the target and both paths to the matching `.hbm` files.

- Specify `--image` and both model paths for a full frame.
- For an upright single-hand crop, replace `--palm-model FILE` with `--skip-palm`.

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
bash "$S/runtime/python/run.sh" --list-models
bash "$S/runtime/python/run.sh" --target x5 --dry-run
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result"
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result" --max-hands 1 --no-save
```

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | auto, x5, s100, s100p, s600 |
| `--palm-model` | path | `null` | Detector file |
| `--landmark-model` | path | `null` | Landmark file |
| `--image` | path | `null` | JPEG or PNG |
| `--score-thres` | float | `0.5` | Minimum palm score |
| `--nms-thres` | float | `0.3` | Suppress above this IoU |
| `--hand-thres` | float | `0.5` | Minimum presence |
| `--max-hands` | int | `2` | Positive proposal cap |
| `--output-dir` | path | `outputs` | JSON directory |
| `--skip-palm` | flag | `false` | Use full oriented crop |
| `--no-save` | flag | `false` | Print only |
| `--list-models` | flag | `false` | List supported model pairs |
| `--dry-run` | flag | `false` | Preview without loading SDK |

<a id="results"></a>
## Results

Successful inference prints a JSON array and exits with 0. The default file is `outputs/hands.json`. The example writes `$O/result/hands.json`.

| Field | Meaning |
| --- | --- |
| `hand_flag` | Hand presence probability |
| `handedness` | Right-hand probability |
| `label` | `Right` at `handedness ≥ 0.5`, otherwise `Left` |
| `landmarks` | 21 floating-point XYZ triples in [skeleton order](../../README.md#expected-results) |

XY are pixels from the top-left corner of the source image. Relative Z is scaled by the ROI side divided by 224. Smaller Z is closer to the camera.

Labels follow MediaPipe’s mirrored selfie convention. Swap labels for anatomical sides on unmirrored images.

An empty array means no hand passed the thresholds. Errors return a nonzero exit code.

<a id="integration-example"></a>
## Integration

### Board inference

Run from the repository root with the X5 files above. The first call runs the full pipeline. The loop shows how to inspect each stage separately.

```python
from pathlib import Path
import cv2
from samples.vision.hand_landmark.runtime.python.pipeline import HandPipeline

root = Path.home() / "hand_landmark_outputs"
image = cv2.imread(str(root/"hand.jpg"))
model = HandPipeline(root/"x5/palm/palm.bin", root/"x5/landmark/landmark.bin", "x5")
try:
    print(model.predict(image))
    tensors, context = model.palm.preprocess(image)
    for roi in model.palm.postprocess(model.palm.infer(tensors), context):
        tensors, context = model.landmark.preprocess(image, roi)
        print(model.landmark.postprocess(model.landmark.infer(tensors), context))
finally:
    model.close()
```

### Host FP32 inference

Use the [Python 3.11 export steps](../../conversion/README.md#export) to create `palm_11.onnx` and `landmark_11.onnx`.

Continue in the same shell at the repository root with `$O` set to the export directory.

```bash
mkdir -p "$O"
curl -fSL https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg -o "$O/hand.jpg"
echo "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12  $O/hand.jpg" | sha256sum -c -
export O
python3 - <<'END'
import os, cv2
from pathlib import Path
from samples.vision.hand_landmark.runtime.python.pipeline import HandPipeline
root = Path(os.environ["O"])
model = HandPipeline(root/"palm_11.onnx", root/"landmark_11.onnx", "onnx")
try:
    print(model.predict(cv2.imread(str(root/"hand.jpg"))))
finally:
    model.close()
END
```

<a id="stage-io"></a>
## Stage interfaces

Both stages take uint8 BGR `(H, W, 3)`. Pass each call’s context to its own postprocessor. The returned float32 heads stay valid across calls.

| Method | `PalmDetector` | `HandLandmark` |
| --- | --- | --- |
| `preprocess` | 192×192 tensors and (scale, left, top) | 224×224 tensors and the sampled ROI |
| `infer` | `regressors` [1,2016,18], `classificators` [1,2016,1] | `landmarks` [1,63], `hand_flag` and `handedness` [1,1] |
| `postprocess` | Ordered list of rotated ROIs | Hand dictionary or `None` |

For input side S, X5 packs uint8 NV12 in a single buffer. UCP uses separate Y [1,S,S,1] and UV [1,S/2,S/2,2] arrays. ONNX uses float32 RGB [1,3,S,S] in [0,1].

1. Fit the frame into 192×192 with a continuous scale and black padding. SSD uses two anchors per stride-8 cell and six per stride-16 cell.
2. Apply sigmoid and stable greedy NMS. Keep up to `--max-hands` palms in descending score order before presence filtering.
3. For the wrist-to-middle-MCP vector, compute clockwise radians `θ = atan2(dx, −dy)`. Shift the center half a box height along that vector and set the crop side to 2.6 times the longer box side.
4. Sample the 224×224 crop by inverse affine mapping with bilinear interpolation and black padding. Use the same matrix to project the 21 XY pairs back to the source.

<a id="troubleshooting"></a>
## Troubleshooting

Check paths, board identity and graph names with `hrt_model_exec model_info`. A metadata error requires the matching NV12 recipe with float32 outputs.

For host tests, match the OpenCV versions used by Python and CMake. If the native crop comparison fails, set `OpenCV_DIR` to the directory containing the matching `OpenCVConfig.cmake`. Run from the repository root.

```bash
python3 -m unittest discover -s samples/vision/hand_landmark/tests -v
```
