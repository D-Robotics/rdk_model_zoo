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

Single fully annotated hand per image, MediaPipe order. This quick check excludes relative Z and handedness.

## Full evaluation and research terms

The training subset above is a smoke check. The full protocol uses all 3,960 images in the [annotated FreiHAND v2 evaluation archive](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html). Use only for non-commercial research and cite Zimmermann et al., FreiHAND, ICCV 2019. Keep the archive read-only and labels, predictions, images and measurements out of Git. Exclude all evaluation images from calibration.

Prepare one manifest on the host. The example pins X5 graphs. For S100, S100P and S600 use the lowercase board name for T, V=17 and EXT=hbm. Run each opset baseline once.

```bash
O=/home/jasperxzy/work/_sandbox/hand_landmark/outputs
D=/home/jasperxzy/work/_shared/datasets/FreiHAND_pub_v2_eval.zip
E=samples.vision.hand_landmark.evaluator
R="$O/evaluation"
mkdir -p "$R"
python3 -m "$E.full" prepare --archive "$D" --output "$R/labels.json" >"$R/prepare.log"
T=x5
V=11
EXT=bin
mkdir -p "$R/$T"
python3 -m "$E.pins" --dataset "$R/labels.json" --target "$T" --export-dir "$O" --output "$R/$T/default.pins.json"
python3 -m "$E.full" predict --dataset "$R/labels.json" --root "$D" --target onnx --palm "$O/palm_$V.onnx" --landmark "$O/landmark_$V.onnx" --output "$R/fp$V"
(cd "$R" && sha256sum "fp$V"/*.json.gz >"fp$V.sha256")
```

By default, pins uses the release manifest. For a mixed-precision experiment, append `--local-models "$PALM" "$LANDMARK"` to the host pins command before inference. Supply the compiled detector first and the landmark graph second. Use a separate output directory and checksums per experiment and run the same pair on the board. The limits field records the thresholds used for scoring.

Transfer the identical labels.json and set the same variables on the board. D can also point to a temporary directory containing evaluation/rgb. Each JPEG is verified. The runner writes atomic batches of 100. Resume only in trusted directories and verify original checksums before restoring transferred checkpoints.

```bash
python3 -m "$E.full" predict --dataset "$R/labels.json" --root "$D" --target "$T" --palm "$O/$T/palm/palm.$EXT" --landmark "$O/$T/landmark/landmark.$EXT" --output "$R/$T/default"
(cd "$R/$T" && sha256sum default/*.json.gz >default.sha256)
```

Return default and default.sha256 to the host. Preserve original checksums. Compare model identities, batches, image order and prediction hashes.

```bash
python3 -m "$E.score" --target "$T" --dataset "$R/labels.json" --pins "$R/$T/default.pins.json" --fp32 "$R/fp$V" --board "$R/$T/default" --output "$R/$T/default.metrics.json" >"$R/$T/default.digest"
```

pipeline keeps the highest scoring palm with the thresholds above. oracle_roi aligns GT joints from wrist to middle MCP, centers the aligned bounds and uses 1.5 times their longest side to isolate stage two. Low scores are saved to distinguish palm misses from presence rejection. PCK also uses 0.05 and 0.1. Detection rate counts frames returning a hand. EPE covers each detected set and the shared subset separately. Z is wrist-relative and normalized independently by the RMS length of 20 finger bones. Mean absolute non-wrist discrepancy is a diagnostic only. It has no millimeter or official leaderboard interpretation.

Local relative limits allow drops of 4 percentage points (0.04) each for PCK@0.2, PCK@0.1, AUC and detection rate and a 15% increase in detected-set EPE against the matching ONNX baseline. These research checks do not confer release approval.

multihand.py accepts --root, --dataset, --target, --palm, --landmark and --output. JSON rows contain image, sha256 and hands, each with xy, mirrored label and optional visible mask. At most two predictions per image are matched with mean normalized distance up to 0.2, maximizing cardinality then minimizing total distance independently of side. Side accuracy covers matches only. Optional --wholebody reads separately licensed COCO-WholeBody annotations, skips crowds and images without valid annotated hands and swaps anatomical labels for unmirrored images. Use explicit negatives for empty-frame false positives.
