English | [简体中文](README_cn.md)

# Paired evaluation

<a id="dataset"></a>
## Dataset

For the 100-frame XY comparison, obtain the [FreiHAND training split](https://lmb.informatik.uni-freiburg.de/projects/freihand/) under its dataset terms. Use the first RGB background variant and exclude calibration images.

The dataset root `$D` must contain `training_K.json`, `training_xyz.json` and images starting at `training/rgb/00000000.jpg`.

<a id="directory"></a>
## Files

- `freihand.py` projects 3D joints to image pixels. `evaluate.py` records and compares single-hand predictions.
- `full.py` prepares the full split and runs batch inference. `pins.py` fixes model hashes and `score.py` computes metrics.
- `multihand.py` matches visible points and scores handedness.

<a id="environment"></a>
## Environment

- **Board** — RDK Ubuntu 22.04 or 24.04 with the supplied SDK, `hbm_runtime`, Python 3.10+, NumPy and OpenCV 4. [Download a model pair](../model/README.md).
- **Host** — Use the [export environment](../conversion/README.md#export) with ONNX Runtime 1.19.2 and the matching FP32 pair.

<a id="command"></a>
## Commands

Run from the repository root on each machine. Set the same variables and use identical read-only images and annotations.

1. On the host, create `set.json` and run FP32 prediction. Save its printed SHA-256 as `F`.
2. Copy `set.json` to X5 and run board prediction. Save its printed SHA-256 as `B`.
3. Return `board.json` and `B` to the host. Set both `F` and `B` before running `compare`.

```bash
O="$HOME/hand_landmark_outputs"
D="$HOME/datasets/freihand"
E=samples.vision.hand_landmark.evaluator

# Host
python3 -m "$E.freihand" --root "$D" --output "$O/set.json" --start 0 --count 100
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" --output "$O/float.json" predict \
  --target onnx --palm-model "$O/palm_11.onnx" --landmark-model "$O/landmark_11.onnx"

# X5
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" --output "$O/board.json" predict \
  --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin"

# Host
python3 -m "$E.evaluate" --root "$D" --dataset "$O/set.json" \
  --output "$O/metrics.json" compare --fp32 "$O/float.json" --fp32-sha256 "$F" \
  --board "$O/board.json" --board-sha256 "$B"
```

Only `--start` (0), `--count` (100) and `--palm-model` (omit on both sides for oriented crops) are optional. Runtime scales with the number of images.

<a id="metrics"></a>
## Metrics

Keep the highest-scoring palm. The palm and hand presence thresholds are both 0.5, with NMS IoU 0.3. Divide each XY Euclidean error by the longer side of the ground-truth landmark box.

| Metric | Definition | Misses |
| --- | --- | --- |
| PCK@0.2 | Fraction of points with normalized error ≤ 0.2 | Score zero |
| AUC | Exact area under the PCK curve on [0, 0.2] divided by 0.2 | Score zero |
| `EPE_px` | Mean point error in pixels on detected frames | Excluded, `null` if all frames miss |

<a id="outputs"></a>
## Outputs

The manifest contains image paths, SHA-256 and 21 XY pairs. JSON predictions bind ordered points to dataset and model digests. `metrics.json` reports both runs with detected and total counts.

<a id="reference-results"></a>
## Reference results

### Board latency and throughput

Each predecoded two-hand frame runs Palm once and Landmark twice. Timing excludes file I/O, drawing and saving.

- **C++** — 10 warmup frames, then 100 timed frames per stream. Dual-stream FPS sums both streams.
- **Python** — 5 warmup frames, then 50 timed frames on one stream.
- **Sources** — Select a board for its environment, regression results and 500-frame tests of each graph with one and two threads. The OE links open the conversion reports.

| RDK | C++ 1× mean / P95 (ms) | 1× FPS | C++ 2× mean / P95 (ms) | 2× FPS | Python mean (ms) | OE |
|---|---:|---:|---:|---:|---:|---|
| [X5](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/pair_6aa49bbb30b6_94a3256166c9/v1/board.json) | 22.88 / 22.99 | 43.68 | 27.19 / 27.42 | 73.45 | 28.70 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_palm_x5/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_x5/hand_landmark/mediapipe_landmark_x5/v2/oe_report.html) |
| [S100](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/pair_ca5f6b994f06_bdf4fab6a7d3/v1/board.json) | 16.03 / 16.38 | 62.36 | 18.45 / 18.84 | 108.30 | 19.79 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_palm_s100/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100/hand_landmark/mediapipe_landmark_s100/v2/oe_report.html) |
| [S100P](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/pair_f79a37f40241_0af17e1ae0f4/v1/board.json) | 13.60 / 13.90 | 73.53 | 16.25 / 16.55 | 122.96 | 16.53 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_palm_s100p/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s100p/hand_landmark/mediapipe_landmark_s100p/v2/oe_report.html) |
| [S600](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/pair_815ee3eaeb6d_5f2578289b53/v1/board.json) | 8.30 / 8.53 | 120.51 | 8.74 / 9.19 | 226.92 | 12.75 | [Palm](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_palm_s600/v2/oe_report.html) · [Landmark](https://model-zoo-web.oss-cn-beijing.aliyuncs.com/assets/rdk_s600/hand_landmark/mediapipe_landmark_s600/v2/oe_report.html) |

For accuracy, generate the FP32 and board results on the same images using the commands above.

<a id="boundaries"></a>
## Scope

The 100-frame comparison scores XY for one fully annotated hand per image in MediaPipe order. Use the full split for relative Z and the multi-hand protocol for handedness.

### Full FreiHAND evaluation

Use all 3,960 images in the [annotated FreiHAND v2 archive](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html).

The dataset is for non-commercial research only. Cite Zimmermann et al., FreiHAND, ICCV 2019.

Keep the archive read-only and the labels, images, predictions and measurements outside Git. Exclude evaluation images from calibration.

#### 1. Prepare the manifest and baseline on the host

Create one manifest and run the baseline once per opset. For X5, set `T=x5`, `V=11` and `EXT=bin`. For S100, S100P or S600, set `T` to the lowercase board name, `V=17` and `EXT=hbm`.

```bash
O="$HOME/hand_landmark_outputs"
D="$HOME/datasets/FreiHAND_pub_v2_eval.zip"
E=samples.vision.hand_landmark.evaluator
R="$O/evaluation"
mkdir -p "$R"
python3 -m "$E.full" prepare --archive "$D" --output "$R/labels.json" >"$R/prepare.log"
T=x5
V=11
EXT=bin
mkdir -p "$R/$T"
python3 -m "$E.pins" --dataset "$R/labels.json" --target "$T" --export-dir "$O" \
  --output "$R/$T/default.pins.json"
python3 -m "$E.full" predict --dataset "$R/labels.json" --root "$D" --target onnx \
  --palm "$O/palm_$V.onnx" --landmark "$O/landmark_$V.onnx" --output "$R/fp$V"
(cd "$R" && sha256sum "fp$V"/*.json.gz >"fp$V.sha256")
```

`pins` uses the release manifest by default. For mixed precision, add `--local-models "$PALM" "$LANDMARK"` to the host `pins` command before inference, detector first. Use separate output directories and checksums for each experiment, and run the same files on the board.

#### 2. Run on the board

Copy `labels.json` to the board and set the same variables. `$D` may point to the archive or a temporary directory containing `evaluation/rgb`. Each JPEG is verified.

The runner writes batches of 100 frames atomically. Resume only in a trusted directory after verifying transferred checkpoints against the original checksums.

```bash
python3 -m "$E.full" predict --dataset "$R/labels.json" --root "$D" --target "$T" \
  --palm "$O/$T/palm/palm.$EXT" --landmark "$O/$T/landmark/landmark.$EXT" \
  --output "$R/$T/default"
(cd "$R/$T" && sha256sum default/*.json.gz >default.sha256)
```

#### 3. Score on the host

Transfer `default/` and `default.sha256` back to the host. Keep the original checksums so `score.py` can verify the models, batches, image order and prediction hashes.

```bash
python3 -m "$E.score" --target "$T" --dataset "$R/labels.json" \
  --pins "$R/$T/default.pins.json" --fp32 "$R/fp$V" --board "$R/$T/default" \
  --output "$R/$T/default.metrics.json" >"$R/$T/default.digest"
```

#### Reading the full report

- `pipeline` uses the highest-scoring palm with the thresholds above. Low scores distinguish palm misses from rejected crops.
- `oracle_roi` isolates the regressor. It aligns the ground-truth wrist to middle MCP axis, centers the aligned bounds and crops a square 1.5 times the longer side.
- Each mode counts misses separately. Detection rate is the fraction of frames with an accepted hand. PCK also uses thresholds 0.05 and 0.1.
- EPE covers each run’s detections and the shared subset separately.
- `relative_z_mae` compares wrist-relative Z after scaling each skeleton by the RMS length of its 20 finger bones. This unitless mean absolute difference excludes the wrist and is separate from official 3D leaderboard metrics.

Against the matching FP32 opset, `limits` allows PCK@0.2, PCK@0.1, AUC and detection rate to drop by up to 4 percentage points (0.04) each. `epe_limit` allows a 15% increase in detected-set EPE.

### Multi-hand evaluation

Run `multihand.py` with `--root`, `--dataset`, `--target`, `--palm`, `--landmark` and `--output`. Each JSON array entry contains `image`, `sha256` and `hands`. Each hand supplies `xy`, a mirrored `label` and an optional `visible` mask.

- Match up to two predictions per image using mean normalized distance ≤ 0.2 over visible points. Maximize the number of matches, then minimize total distance.
- Matching ignores handedness. Side accuracy covers matched hands only.
- For separately licensed COCO-WholeBody annotations, add `--wholebody`. The adapter skips crowds and images without valid hand annotations, and swaps anatomical labels for unmirrored images.
- Include explicit negatives with `hands: []` in a custom manifest to measure empty-frame false positives.
