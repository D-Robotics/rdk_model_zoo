English | [简体中文](README_cn.md)

# Paired evaluation

<a id="dataset"></a>
## Dataset

Obtain [FreiHAND](https://lmb.informatik.uni-freiburg.de/projects/freihand/) under its dataset terms. Use the first RGB background variant of the training split, excluding calibration images. D must contain `training_K.json`, `training_xyz.json` and `training/rgb/00000000.jpg` onwards. The example projects the first 100 frames.

<a id="directory"></a>
## Files

`freihand.py` projects camera coordinates. `evaluate.py` records and compares predictions.

<a id="environment"></a>
## Environment

Use a matching RDK Ubuntu 22.04 or 24.04 image with Python 3.10+, NumPy, OpenCV 4 and the board-provided `hbm_runtime`. Keep the SDK shipped with the image. The host also needs ONNX Runtime 1.19.2 and the exported pair.

<a id="command"></a>
## Commands

Run from the repository root. Set the same variables on each machine. Use read-only copies of the same images and labels. Run the first two commands on the host, the third on X5, and the comparison on the host after transferring the board output. Preserve the two printed SHA-256 values as F and B.

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
S=samples/vision/hand_landmark
D=/home/jasperxzy/work/_shared/freihand
E=samples.vision.hand_landmark.evaluator
python3 -m "$E.freihand" --root "$D" --output "$O/set.json" --start 0 --count 100
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" --output "$O/float.json" predict --target onnx --palm-model "$O/palm_11.onnx" --landmark-model "$O/landmark_11.onnx"
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" --output "$O/board.json" predict --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin"
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" --output "$O/metrics.json" compare --fp32 "$O/float.json" --fp32-sha256 "$F" --board "$O/board.json" --board-sha256 "$B"
```

Only `--start` (0), `--count` (100) and `--palm-model` (omit on both sides for oriented crops) are optional. Runtime scales with the number of images.

<a id="metrics"></a>
## Metrics

Use the highest scoring palm, score and presence thresholds 0.5, NMS IoU 0.3. Normalize XY Euclidean error by the longer side of the GT landmark bounding box. PCK@0.2 counts errors ≤ 0.2. AUC is the exact area under PCK on [0,0.2] divided by 0.2. Misses score zero for both. EPE_px averages pixel error on detected frames only and is null if all miss.

<a id="outputs"></a>
## Outputs

The manifest contains image paths, SHA-256 and 21 XY pairs. JSON predictions bind ordered points to dataset and model digests. `metrics.json` reports both runs with detected and total counts.

<a id="reference-results"></a>
## Reference results

No published baseline. Generate both runs with the same subset above.

<a id="boundaries"></a>
## Scope

Single fully annotated hand per image, MediaPipe order. Relative Z and handedness are excluded.
