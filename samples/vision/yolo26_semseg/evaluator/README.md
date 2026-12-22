English | [简体中文](README_cn.md)

# YOLO26 SemSeg · ADE20K

<a id="dataset"></a>
## Dataset and input identity

Download ADEChallengeData2016.zip from the [official ADE20K challenge](https://ade20k.csail.mit.edu/). Extract and verify on the data host.

```bash
unzip ADEChallengeData2016.zip -d /data
ROOT=/data/ADEChallengeData2016
set -- "$ROOT"/images/validation/*.jpg
test "$#" -eq 2000 || exit 1
for f do
  id=$(basename "$f" .jpg)
  test -f "$ROOT/annotations/validation/$id.png" || exit 1
done
```

Use the official ADEChallengeData2016 split with 2,000 images/validation/*.jpg and matching annotations/validation/*.png.

<a id="directory"></a>
## Directory structure

eval_ade20k.py provides eval and parity. Keep reports outside this directory.

<a id="environment"></a>
## Environment

Use Python 3.10+, NumPy and OpenCV 4.x. Board inference requires the matching RDK system image and hbm_runtime. Install onnxruntime for CPU evaluation.

<a id="command"></a>
## Commands and saved-output format

All listed arguments are required for the indicated mode.

| Argument | Mode | Value |
|---|---|---|
| `--root` | eval, parity | ADEChallengeData2016/ |
| `--backend` | eval, parity | x5 / s100 / s100p / s600 or onnx (eval only) |
| `--model` | eval, parity | Matching .onnx, .bin or .hbm |
| `--output` | eval, parity | New JSON path |
| `--cpp-dir` | parity | 100 C++ maps named `<image-stem>.png` |

Wall-clock time for all 2,000 images includes file I/O, preprocessing, inference, decoding and metric accumulation. Inference FPS alone cannot predict it. The 100-image parity check also starts C++ once per image. See [Reference results](#reference-results).

Run from this directory. Use new output paths and an existing writable parent. Build the native executable first for parity.

```bash
ROOT=/data/ADEChallengeData2016
MODEL=../model/x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
python3 eval_ade20k.py eval --backend onnx --root "$ROOT" --model /data/semseg/onnx/yolo26n-sem-ade20k_op11.onnx --output /data/cpu.json
python3 eval_ade20k.py eval --backend x5 --root "$ROOT" --model "$MODEL" --output /data/x5.json
mkdir /data/ids
images=("$ROOT"/images/validation/*.jpg)
for img in "${images[@]:0:100}"; do
  name=$(basename "$img" .jpg)
  ../runtime/cpp/build/x5/yolo26_semseg --model-path "$MODEL" --test-img "$img" --output "/data/ids/$name.png" || exit 1
done < /dev/null
python3 eval_ade20k.py parity --backend x5 --root "$ROOT" --model "$MODEL" --cpp-dir /data/ids --output /data/parity.json
```

<a id="metrics"></a>
## Metrics and alignment

Resize labels with nearest neighbors. Exclude void 0 and padding, subtract one from IDs 1–150. Average IoU over classes with target pixels. Pixel accuracy is correct divided by valid pixels.

<a id="outputs"></a>
## Output artifacts

JSON contains model_sha256 and the 150×150 confusion matrix (target rows). parity compares the first 100 sorted canvases and exits nonzero on any different pixel.

<a id="reference-results"></a>
## Reference results

At frozen commit `b3b4d222`, we reran the 100-image Python/C++ pixel comparison and the one- and two-stream benchmarks (Runtime and C++ end-to-end) for all 20/20 combinations. Every comparison found zero differing pixels.

- **9/20 full ADE20K runs** (S100, S100P and S600 × `m/l/x`) used the frozen evaluator to measure accuracy on all 2,000 images.
- **11/20 full ADE20K results** (X5 × `n/s/m/l/x` and S100, S100P and S600 × `n/s`) come from earlier board runs. Each artifact's SHA-256 matches the selected artifact exactly. Those runs used the same 2,000 validation images, 584,497,884 valid pixels, 150×150 confusion matrix and decoding steps (letterbox, bilinear upsampling, argmax) as `b3b4d222`. The 100-image checks at that commit confirmed pixel parity for all 11 combinations.

FP32 uses the ONNX graph compiled for each platform. PA is pixel accuracy. Δ is the board result minus FP32 in percentage points.

| YOLO26 | Platform | FP32 mIoU (%) | Board mIoU (%) | Δ mIoU (pp) | FP32 PA (%) | Board PA (%) | Δ PA (pp) |
|---|---|---|---|---|---|---|---|
| n | X5 | 38.7727 | 38.1431 | -0.6296 | 77.9446 | 77.4168 | -0.5277 |
| n | S100 | 38.7727 | 36.7703 | -2.0025 | 77.9446 | 77.0429 | -0.9016 |
| n | S100P | 38.7727 | 36.7703 | -2.0025 | 77.9446 | 77.0429 | -0.9016 |
| n | S600 | 38.7727 | 36.7836 | -1.9891 | 77.9446 | 77.0619 | -0.8827 |
| s | X5 | 45.6457 | 44.9716 | -0.6741 | 80.5328 | 80.3388 | -0.1941 |
| s | S100 | 45.6457 | 44.7288 | -0.9169 | 80.5328 | 80.2222 | -0.3106 |
| s | S100P | 45.6457 | 44.7288 | -0.9169 | 80.5328 | 80.2222 | -0.3106 |
| s | S600 | 45.6457 | 44.5759 | -1.0698 | 80.5328 | 80.1948 | -0.3381 |
| m | X5 | 47.2742 | 46.4086 | -0.8656 | 81.2833 | 81.0180 | -0.2653 |
| m | S100 | 47.2742 | 46.5203 | -0.7539 | 81.2833 | 81.0187 | -0.2646 |
| m | S100P | 47.2742 | 46.4920 | -0.7821 | 81.2833 | 81.0141 | -0.2692 |
| m | S600 | 47.2742 | 46.4852 | -0.7890 | 81.2833 | 81.0073 | -0.2760 |
| l | X5 | 49.8677 | 48.8794 | -0.9883 | 82.3303 | 82.0334 | -0.2969 |
| l | S100 | 49.8677 | 48.9282 | -0.9396 | 82.3303 | 81.9676 | -0.3627 |
| l | S100P | 49.8677 | 49.0116 | -0.8561 | 82.3303 | 81.9749 | -0.3554 |
| l | S600 | 49.8677 | 49.0352 | -0.8325 | 82.3303 | 82.0044 | -0.3259 |
| x | X5 | 51.2941 | 48.7381 | -2.5560 | 82.7643 | 81.9511 | -0.8132 |
| x | S100 | 51.2941 | 50.4156 | -0.8786 | 82.7643 | 82.4320 | -0.3323 |
| x | S100P | 51.2941 | 50.4120 | -0.8821 | 82.7643 | 82.4368 | -0.3275 |
| x | S600 | 51.2941 | 50.4499 | -0.8443 | 82.7643 | 82.4515 | -0.3128 |

<a id="boundaries"></a>
## Input requirements

eval accepts onnx, x5, s100, s100p and s600. parity uses a board backend and zero-based single-channel uint8 PNGs including padding.
