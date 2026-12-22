English | [简体中文](README_cn.md)

# RTMPose evaluation

<a id="dataset"></a>
## Datasets

For body-17 use [COCO](https://cocodataset.org/#download) val2017 (5,000 images). Run from the repository root. For wholebody-133 or hand-21 use [COCO-WholeBody v1.0](https://github.com/jin-s13/COCO-WholeBody) validation annotations with the same images. For hand-21 [OneHand10K](https://mmpose.readthedocs.io/en/latest/dataset_zoo/2d_hand_keypoint.html) use MMPose test JSON and the image root matching `file_name`. The number of regions is counted from annotations.

```bash
export D="$HOME/rtmpose-work"
mkdir -p "$D"
curl -fL https://images.cocodataset.org/zips/val2017.zip -o "$D/val.zip"
curl -fL https://images.cocodataset.org/annotations/annotations_trainval2017.zip -o "$D/annotations.zip"
unzip "$D/val.zip" -d "$D"
unzip "$D/annotations.zip" -d "$D"
```

<a id="directory"></a>
## Directory

`evaluate.py` implements both stages. `sigmas.json` stores 133 OKS tolerances from MMPose.

<a id="environment"></a>
## Environment

Python 3.10, NumPy 1.23, OpenCV 4.6 and image-provided `hbm_runtime`. Use X5 DNN 1.24.5 or S UCP/DNN 3.13.6 with a compatible RDK OS image. For scoring use Python 3.10 and `python3 -m pip install numpy==1.23.5 opencv-python==4.6.0.66 onnxruntime==1.19.0 xtcocotools==1.14.3`. Keep identical models, repository files and images on both machines.

<a id="command"></a>
## Capture and score

Run Bash at the repository root. Set ARGS on both machines. Run capture on board. Record the printed SHA-256 separately, copy the capture to the host, then paste that trusted digest at `read` before score. Use new output files. Time scales with ROI count and two inference passes.

```bash
export D="$HOME/rtmpose-work"
ARGS=(--target x5 --variant body-17 --dataset coco --annotations "$D/annotations/person_keypoints_val2017.json" --images "$D/val2017" --model-path "$D/build/compiled/rtmpose_body_17_x5.bin" --onnx "$D/export/model.onnx" --capture "$D/capture.json")
```

```bash
python3 -m samples.vision.rtmpose.evaluator.evaluate capture "${ARGS[@]}"
```

```bash
read -r DIGEST
python3 -m samples.vision.rtmpose.evaluator.evaluate score "${ARGS[@]}" --sha256 "$DIGEST" --report "$D/report.json"
```

All flags are required, with no defaults.

| Stage | Flags | Values |
| --- | --- | --- |
| capture / score | `--target`, `--variant`, `--dataset` | x5/s100/s100p/s600 · body-17/hand-21/wholebody-133 · coco/wholebody/onehand10k |
| capture / score | `--annotations`, `--images` | JSON · image root |
| capture / score | `--model-path`, `--onnx`, `--capture` | BIN/HBM · FP32 ONNX · JSON |
| score | `--sha256`, `--report` | capture SHA-256 · JSON |

<a id="metrics"></a>
## Metrics

Non-crowd GT boxes, no detection or flip testing. Rank predictions by mean peak score. COCO OKS AP averages 0.50–0.95 in 0.05 steps, up to 20 predictions per image. WholeBody order is body, feet, face, left hand, right hand. Hand-only AP is separate for each side. OneHand10K averages per-joint visible fractions with distance strictly below 0.2 × max(box width, height).

<a id="outputs"></a>
## Outputs

Capture stores ordered points and source hashes. The score report includes `count`, `source`, `capture_sha256`, `board` and `fp32`. SHA-256 detects changes against an independently retained digest.

<a id="reference-results"></a>
## Reference results

COCO-WholeBody v1.0 validation, all 5,000 images. The 17-point run uses `--dataset coco` with the body fields in the same WholeBody JSON. Use `--dataset wholebody` for hands and full body. GT boxes yield 6,352 persons, 1,859 left and 2,097 right hands. AP is on a 0–100 scale. FP32 is ONNX Runtime 1.19.0. Both exports round to the same AP.

| Target | Body AP | Left AP | Right AP | WholeBody AP |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 72.53 | 67.14 | 62.90 | 58.96 |
| x5 | 70.25 | 65.91 | 61.29 | 56.22 |
| s100 | 72.03 | 67.02 | 62.39 | 58.20 |
| s100p | 72.03 | 67.02 | 62.39 | 58.20 |
| s600 | 72.03 | 67.03 | 62.40 | 58.20 |

Use `--activation-int16` with O1 for X5 and S body, O0 for S hands and full body. Calibration used 32 crops per subject type from this validation set. Excluding all 160 calibration candidates and 100 tuning images leaves 4,740 images. The largest S-series loss on this slice is 0.54 AP. X5 loses 2.32 body, 0.87 left, 1.44 right and 2.59 whole-body AP. Local builds depend on the calibration set.

<a id="boundaries"></a>
## Scope

Use the same pinned pair, images, ROI order, affine sampling and decoder. FP32 takes normalized RGB, hardware takes NV12. Differences include color conversion. GT-box AP is conditional on localization.
