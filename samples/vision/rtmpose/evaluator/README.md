English | [简体中文](README_cn.md)

# RTMPose accuracy and throughput

<a id="dataset"></a>
## Datasets

Choose annotations for the model you want to evaluate. The evaluator counts valid boxes from the annotations.

- `body-17` uses [COCO](https://cocodataset.org/#download) val2017 (5,000 images) and person keypoints.
- `wholebody-133` and `hand-21` use [COCO-WholeBody v1.0](https://github.com/jin-s13/COCO-WholeBody) validation annotations with the same images.
- `hand-21` also supports [OneHand10K](https://mmpose.readthedocs.io/en/latest/dataset_zoo/2d_hand_keypoint.html). Use the MMPose test JSON and set the image root to match `file_name`.

From the repository root, download COCO images into `$D/val2017` and annotations into `$D/annotations`.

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

- `evaluate.py` captures board predictions and scores them against FP32 on the host.
- `sigmas.json` contains the 133 MMPose keypoint tolerances used for OKS.

<a id="environment"></a>
## Environment

Use the same code, images, annotations, compiled graph and FP32 ONNX model on both machines.

- **Board** — Python 3.10, NumPy 1.23, OpenCV 4.6 and `hbm_runtime` from RDK OS with X5 DNN 1.24.5 or S UCP/DNN 3.13.6.
- **Host** — Install the scoring packages in a Python 3.10 environment.

```bash
python3 -m pip install numpy==1.23.5 opencv-python==4.6.0.66 onnxruntime==1.19.0 xtcocotools==1.14.3
```

<a id="command"></a>
## Capture and score

**1. Configure both machines.** Run Bash from the repository root and use fresh output paths for both stages. Runtime scales with the number of boxes and includes two inference passes per box.

```bash
export D="$HOME/rtmpose-work"
ARGS=(--target x5 --variant body-17 --dataset coco --annotations "$D/annotations/person_keypoints_val2017.json" --images "$D/val2017" --model-path "$D/build/compiled/rtmpose_body_17_x5.bin" --onnx "$D/export/model.onnx" --capture "$D/capture.json")
```

**2. Capture on the board.** Save the printed SHA-256 separately and copy `$D/capture.json` to the host.

```bash
python3 -m samples.vision.rtmpose.evaluator.evaluate capture "${ARGS[@]}"
```

**3. Score on the host.** Paste the board digest when `read` waits for input.

```bash
read -r DIGEST
python3 -m samples.vision.rtmpose.evaluator.evaluate score "${ARGS[@]}" --sha256 "$DIGEST" --report "$D/report.json"
```

Each flag is required for the indicated stage.

| Stage | Flags | Values |
| --- | --- | --- |
| capture / score | `--target`, `--variant`, `--dataset` | x5/s100/s100p/s600 · body-17/hand-21/wholebody-133 · coco/wholebody/onehand10k |
| capture / score | `--annotations`, `--images` | JSON · image root |
| capture / score | `--model-path`, `--onnx`, `--capture` | BIN/HBM · FP32 ONNX · JSON |
| score | `--sha256`, `--report` | capture SHA-256 · JSON |

<a id="metrics"></a>
## Metrics

Use non-crowd ground-truth boxes with detection and flip testing disabled. Rank predictions by the mean keypoint score.

- **COCO OKS AP** averages over thresholds 0.50–0.95 in steps of 0.05, with up to 20 predictions per image.
- **WholeBody** orders landmarks by body, feet, face, left hand and right hand. The hand model reports AP separately for each side.
- **OneHand10K PCK@0.2** counts a visible joint as correct when its distance is strictly below 0.2 × the longer box edge. Average the hit rates across joints with visible annotations.

<a id="outputs"></a>
## Outputs

- `$D/capture.json` stores keypoints in box order and hashes of the source files.
- `$D/report.json` records `count`, `source`, `capture_sha256`, `board` and `fp32`. Multiply AP by 100 to compare it with the table below.

<a id="reference-results"></a>
## Reference results

### COCO-WholeBody v1.0 accuracy

The 5,000 validation images contain 6,352 person boxes, 1,859 left hands and 2,097 right hands. AP uses a 0–100 scale. Both FP32 exports give the same rounded AP with ONNX Runtime 1.19.0.

Use `--dataset coco` for the 17 body points in the WholeBody JSON. Use `--dataset wholebody` for hands and full-body poses.

| Target | Body AP | Left AP | Right AP | WholeBody AP |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 72.53 | 67.14 | 62.90 | 58.96 |
| x5 | 70.25 | 65.91 | 61.29 | 56.22 |
| s100 | 72.03 | 67.02 | 62.39 | 58.20 |
| s100p | 72.03 | 67.02 | 62.39 | 58.20 |
| s600 | 72.03 | 67.03 | 62.40 | 58.20 |

- **Compilation** — Use `--activation-int16` with O1 for all X5 models and S-series body models. Use O0 for S-series hand and whole-body models.
- **Calibration** — Each subject type used 32 validation crops. Excluding 160 calibration candidates and 100 tuning images leaves 4,740 images.
- **AP loss versus FP32 on those 4,740 images** — At most 0.54 AP on S-series boards. X5 loses 2.32 for body, 0.87 for left hand, 1.44 for right hand and 2.59 for whole body. Changing calibration images can change these values.

<a id="performance"></a>
## Board throughput

The table shows aggregate FPS for one / two streams with X5 DNN 1.24.5 or S UCP 3.13.6. Runtime uses `hrt_model_exec perf`. C++ includes preprocessing, inference, decoding and result verification.

| Target | Variant | Runtime FPS 1 / 2 | C++ FPS 1 / 2 |
| --- | --- | ---: | ---: |
| x5 | body-17 | 99.65 / 94.45 | 64.14 / 92.95 |
| x5 | hand-21 | 39.85 / 41.88 | 34.52 / 41.77 |
| x5 | wholebody-133 | 29.32 / 30.50 | 25.45 / 30.53 |
| s100 | body-17 | 965.17 / 1337.59 | 296.99 / 583.98 |
| s100 | hand-21 | 289.75 / 317.04 | 143.96 / 284.82 |
| s100 | wholebody-133 | 281.79 / 307.52 | 162.85 / 307.15 |
| s100p | body-17 | 1201.98 / 1715.43 | 385.40 / 752.85 |
| s100p | hand-21 | 324.87 / 352.73 | 174.72 / 339.39 |
| s100p | wholebody-133 | 322.11 / 350.71 | 196.89 / 349.48 |
| s600 | body-17 | 1441.80 / 2841.93 | 560.09 / 1046.54 |
| s600 | hand-21 | 511.70 / 950.81 | 299.14 / 568.38 |
| s600 | wholebody-133 | 505.50 / 934.35 | 278.53 / 527.27 |

### Reproduce the measurements

Run from the board's repository root with the [matching model](../model/README.md) and [C++ dependencies](../runtime/cpp/README.md#dependencies). Before each X5 run, check that all CPU governors are set to `performance`.

```bash
export D="$HOME/rtmpose-work"
export TARGET=s100
export MODEL="$D/models/rtmpose_body_17_${TARGET}.hbm"
export PATH="/usr/hobot/bin:/usr/sbin:$PATH"
cmake -S samples/vision/rtmpose/runtime/cpp -B "$D/bench-$TARGET" -DRDK_TARGET="$TARGET" -DCMAKE_BUILD_TYPE=Release
cmake --build "$D/bench-$TARGET" --target rtmpose_bench -j2
for n in 1 2; do
  hrt_model_exec perf --model_file "$MODEL" --thread_num "$n" --frame_count 1000
  "$D/bench-$TARGET/rtmpose_bench" "$MODEL" body-17 datasets/coco/assets/bus.jpg "$n" 48 390 245 905
done
```

- **Inputs** — Use the bus image and box above for body and whole-body models. For hands, use OneHand10K [33.jpg](https://raw.githubusercontent.com/open-mmlab/mmpose/v1.3.2/tests/data/onehand10k/33.jpg) with box `61 154 95 222`. Match the variant and model file.
- **C++** — Each stream runs an independent session with 20 warmups and 500 timed frames. OpenCV uses all online CPUs. Timing excludes file I/O, image decoding and drawing.
- **`FRAME`** gives the stream ID followed by preprocessing, inference, decoding and total time in milliseconds.
- **`BENCH`** gives streams, frames per stream, warmups, OpenCV threads and shared elapsed milliseconds. Aggregate FPS is `1000 × streams × frames per stream / elapsed_ms`.

<a id="boundaries"></a>
## Scope

GT-box AP measures pose accuracy given a known subject location. Keep the model pair, images, box order, affine sampling and decoder fixed. The comparison includes color conversion because FP32 uses normalized RGB and the board uses NV12.
