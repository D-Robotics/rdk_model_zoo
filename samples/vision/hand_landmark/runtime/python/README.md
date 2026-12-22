English | [简体中文](README_cn.md)

# Python inference

<a id="overview"></a>
## Overview

This sample uses [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) to locate palms, then estimate 21 landmarks and handedness per crop. Both networks run in the same pipeline.

<a id="directory"></a>
## Files

`run.sh` launches `main.py`. `cli.py` selects files and writes JSON. `pipeline.py` contains both stages and geometry.

<a id="environment"></a>
## Environment

Use a matching RDK Ubuntu 22.04 or 24.04 image with Python 3.10+, NumPy, OpenCV 4 and the board-provided `hbm_runtime`. Keep the SDK shipped with the image.

```bash
python3 -c "import cv2, numpy, hbm_runtime"
```

<a id="usage"></a>
## Usage

Build both files with the [conversion guide](../../conversion/README.md). Place the X5 pair under `$O/x5` as shown below. For S, select the exact target and its two HBM paths. Run the commands from the repository root. See the [download instructions](../../model/README.md). Pass both model paths and an image explicitly. Without arguments the CLI reports missing inputs or unknown hardware. For crop-only mode supply an upright hand image, omit `--palm-model` and add `--skip-palm`.

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
mkdir -p "$O"
curl -fSL https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg -o "$O/hand.jpg"
echo "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12  $O/hand.jpg" | sha256sum -c -
bash "$S/runtime/python/run.sh" --list-models
bash "$S/runtime/python/run.sh" --target x5 --dry-run
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result"
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result" --max-hands 1 --no-save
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
| `--list-models` | flag | `false` | List manual pairs |
| `--dry-run` | flag | `false` | Preview without loading SDK |

<a id="results"></a>
## Results

Exit 0 prints a JSON array and saves `outputs/hands.json` by default. Each hand contains `hand_flag` (presence), `handedness` (Right probability), `label` (Right at ≥ 0.5, otherwise Left) and `landmarks` (21 XYZ triples). XY are source pixels from the top left, Z is relative depth scaled by ROI size / 224. Smaller Z is closer. Labels follow the MediaPipe mirrored selfie convention. Swap labels for an unmirrored camera if anatomical sides are required. An empty array means no accepted hand. Errors exit nonzero.

<a id="integration-example"></a>
## Integration

From the repository root on X5 with the files above

```python
from pathlib import Path
import cv2
from samples.vision.hand_landmark.runtime.python.pipeline import HandPipeline

root = Path("/home/jasperxzy/work/_sandbox/hand_landmark/outputs")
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

<a id="stage-io"></a>
## Stage interfaces

The 192×192 letterbox uses a continuous scale and zero padding. SSD uses two anchors per stride-8 cell and six per stride-16 cell. After sigmoid and stable greedy NMS, the wrist-to-middle-MCP vector gives θ = atan2(dx, −dy). Shift the box center half its height along this axis and take 2.6 times its longer side. Sample a 224×224 crop with inverse affine mapping, bilinear interpolation and zero padding. Process at most `--max-hands` proposals in score order before presence filtering.

Each preprocess takes uint8 BGR HWC and returns named tensors and call-local context. X5 packs NV12. UCP splits Y [1,H,W,1] and UV [1,H/2,W/2,2]. Infer returns owned float32 arrays. Palm heads are `regressors` [1,2016,18] and `classificators` [1,2016,1]. Landmark heads are `landmarks` [1,63], `hand_flag` and `handedness` [1,1]. Postprocessing returns a list of ROIs or a single hand dictionary / None respectively.

<a id="troubleshooting"></a>
## Troubleshooting

Check paths, board identity and graph names with `hrt_model_exec model_info`. A metadata error requires the matching NV12 recipe with float32 outputs.
