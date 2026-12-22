English | [简体中文](README_cn.md)

# Hand landmarks

<a id="overview"></a>
## Overview

This sample uses [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) to locate palms, then estimate 21 landmarks and handedness per crop. Both networks run in the same pipeline.

<a id="directory"></a>
## Files

`conversion/` exports and compiles graphs. `model/` maps local pairs. `runtime/` contains Python and C++. `test_data/` describes inputs. `evaluator/` scores predictions. `tests/` checks geometry and SDK behavior.

<a id="support-matrix"></a>
## Supported configurations

Download the default graph pairs from OSS or compile locally. Paths are relative to `$O`. The v2 pair uses 12 augmented views of one scene for Palm and two crops for Landmark. Use a fresh output directory when upgrading from v1.

The Web catalog provides deployment files, performance measurements and conversion reports. Follow the [paired evaluation protocol](evaluator/README.md) in this repository to compare both stages against the matching FP32 ONNX pair on identical images. Local acceptance allows a drop of up to four percentage points each for detection rate, PCK@0.2, PCK@0.1 and AUC, and an EPE increase of up to 15%. Single-hand XY evaluation does not establish multi-hand or handedness accuracy.

| Target | OE / march | Palm | Landmark | Runtime |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="prerequisites"></a>
## Requirements

Use a matching RDK Ubuntu 22.04 or 24.04 image with Python 3.10+, NumPy, OpenCV 4 and the board-provided `hbm_runtime`. Keep the SDK shipped with the image.

<a id="quickstart"></a>
## Quick start

Run from the repository root. For a host-only FP32 run, use Python 3.11 in a virtual environment.

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
python3 -m pip install numpy==1.26.4 onnx==1.16.2 onnxruntime==1.19.2 tflite==2.18.0 tflite-runtime==2.14.0 opencv-python-headless==4.10.0.84 PyYAML
python3 -m samples.vision.hand_landmark.conversion.export --output-dir "$O"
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

Run from the repository root on the board. The downloader requires PyYAML, verifies both hashes and preserves existing files. Skip the download for custom builds. Example for X5 follows.

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
mkdir -p "$O"
curl -fSL https://storage.googleapis.com/mediapipe-tasks/hand_landmarker/woman_hands.jpg -o "$O/hand.jpg"
echo "70cbeb38e198c9862202e0979c21a99b40ca980d3e7b250176c85b1636a40f12  $O/hand.jpg" | sha256sum -c -
python3 samples/vision/hand_landmark/model/download.py --target x5 --output-dir "$O"
test -s "$O/x5/palm/palm.bin" && test -s "$O/x5/landmark/landmark.bin"
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result"
python3 -m json.tool "$O/result/hands.json"
```

<a id="expected-results"></a>
## Output and skeleton

Exit 0 prints a JSON array and saves `outputs/hands.json` by default. Each hand contains `hand_flag` (presence), `handedness` (Right probability), `label` (Right at ≥ 0.5, otherwise Left) and `landmarks` (21 XYZ triples). XY are source pixels from the top left, Z is relative depth scaled by ROI size / 224. Smaller Z is closer. Labels follow the MediaPipe mirrored selfie convention. Swap labels for an unmirrored camera if anatomical sides are required. An empty array means no accepted hand. Errors exit nonzero.

The 192×192 letterbox uses a continuous scale and zero padding. SSD uses two anchors per stride-8 cell and six per stride-16 cell. After sigmoid and stable greedy NMS, the wrist-to-middle-MCP vector gives θ = atan2(dx, −dy). Shift the box center half its height along this axis and take 2.6 times its longer side. Sample a 224×224 crop with inverse affine mapping, bilinear interpolation and zero padding. Process at most `--max-hands` proposals in score order before presence filtering.

| Region | Connected indices |
| --- | --- |
| Palm | 0–5–9–13–17–0 |
| Thumb | 0–1–2–3–4 |
| Index | 5–6–7–8 |
| Middle | 9–10–11–12 |
| Ring | 13–14–15–16 |
| Little | 17–18–19–20 |

<a id="entry-points"></a>
## Guides

[model](model/README.md) · [conversion](conversion/README.md) · [runtime/python](runtime/python/README.md) · [runtime/cpp](runtime/cpp/README.md) · [test_data](test_data/README.md) · [evaluator](evaluator/README.md)

```bash
python3 -m unittest discover -s samples/vision/hand_landmark/tests -v
```

<a id="license"></a>
## License

[Apache-2.0](../../../LICENSE) · [MediaPipe](conversion/UPSTREAM_NOTICE.md)
