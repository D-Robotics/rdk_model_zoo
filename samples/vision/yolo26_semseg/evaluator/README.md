English | [简体中文](README_cn.md)

# YOLO26 SemSeg · ADE20K

<a id="dataset"></a>
## ADE20K validation set

Download `ADEChallengeData2016.zip` from the [official ADE20K challenge](https://ade20k.csail.mit.edu/) and extract it to `$HOME/datasets`.

```bash
mkdir -p "$HOME/datasets"
unzip ADEChallengeData2016.zip -d "$HOME/datasets"
ROOT="$HOME/datasets/ADEChallengeData2016"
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

```text
evaluator/
└── eval_ade20k.py          # Measure ADE20K accuracy or compare Python and C++ masks
```

Use `eval` for accuracy and `parity` for mask comparisons. Save reports outside this directory.

<a id="environment"></a>
## Environment

Use Python 3.10+, NumPy and OpenCV 4.x. Board inference requires the matching RDK system image and hbm_runtime. Install onnxruntime for CPU evaluation.

<a id="command"></a>
## Evaluation commands

All listed arguments are required for the indicated mode.

| Argument | Mode | Value |
|---|---|---|
| `--root` | eval, parity | ADEChallengeData2016/ |
| `--backend` | eval, parity | x5 / s100 / s100p / s600 or onnx (eval only) |
| `--model` | eval, parity | Matching .onnx, .bin or .hbm |
| `--output` | eval, parity | New JSON path |
| `--cpp-dir` | parity | 100 C++ maps named `<image-stem>.png` |

A full run processes 2,000 images and includes file I/O, preprocessing, inference, decoding and metric accumulation. The comparison loop starts the C++ program once per image for the first 100 images.

Run these Bash commands from this directory using new report paths in a writable directory. Prepare the [ONNX graph](../conversion/README.md#export) and [X5 model](../model/README.md#preparation), then [build the C++ program](../runtime/cpp/README.md#build) for mask comparison.

```bash
ROOT="$HOME/datasets/ADEChallengeData2016"
WORK_DIR="$HOME/semseg-work"
MODEL=../model/x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
python3 eval_ade20k.py eval --backend onnx --root "$ROOT" --model "$WORK_DIR/onnx/yolo26n-sem-ade20k_op11.onnx" --output "$WORK_DIR/cpu.json"
python3 eval_ade20k.py eval --backend x5 --root "$ROOT" --model "$MODEL" --output "$WORK_DIR/x5.json"
mkdir -p "$WORK_DIR/ids"
images=("$ROOT"/images/validation/*.jpg)
for img in "${images[@]:0:100}"; do
  name=$(basename "$img" .jpg)
  ../runtime/cpp/build/x5/yolo26_semseg --model-path "$MODEL" --test-img "$img" --output "$WORK_DIR/ids/$name.png" || exit 1
done < /dev/null
python3 eval_ade20k.py parity --backend x5 --root "$ROOT" --model "$MODEL" --cpp-dir "$WORK_DIR/ids" --output "$WORK_DIR/parity.json"
```

<a id="metrics"></a>
## Metrics

- Resize annotations to the unpadded region with nearest-neighbor interpolation. Ignore padding and void label 0, then map labels 1–150 to IDs 0–149.
- Mean IoU (mIoU) averages intersection over union across classes present in the ground truth.
- Pixel accuracy (PA) is the fraction of valid pixels assigned the correct class.

<a id="outputs"></a>
## Outputs

Both modes write the model digest (`model_sha256`), backend and image count to the JSON file at `--output`.

- `eval` includes `miou`, `pixel_accuracy` and a 150×150 confusion matrix with ground truth in rows and predictions in columns.
- `parity` compares the full canvases for the first 100 images in filename order. It records the total in `different_pixels` and exits with code 1 if any pixel differs.

<a id="reference-results"></a>
## Reference results

### ADE20K accuracy

All 20 board and model combinations use the same 2,000 ADE20K validation images with 584,497,884 valid pixels. Each runtime letterboxes the image, upsamples class scores with bilinear interpolation and applies argmax.

Python and C++ produce identical class-ID masks on the first 100 images for each combination.

The FP32 baseline uses the input ONNX graph for each platform. Δ is the board result minus FP32 in percentage points (pp).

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

### Single- and dual-stream throughput

- Runtime reports median FPS over three rounds with one and two submission threads, respectively.
- C++ reports aggregate FPS for one and two streams from in-memory BGR input to class IDs, excluding file I/O. See the [C++ benchmark command](../runtime/cpp/README.md#run).
- Both CPU and BPU governors used `performance` mode. Temperatures span all thermal zones sampled before and after each round.

| YOLO26 | Platform | Runtime FPS (1 / 2) | C++ FPS (1 / 2) | CPU / BPU (MHz) | Temperature (°C) |
|---|---|---|---|---|---|
| n | X5 | 108.81 / 172.72 | 14.18 / 27.35 | 1500 / 996 | 50.72–55.60 |
| n | S100 | 864.93 / 1131.16 | 63.52 / 73.76 | 1500 / 1000 | 50.24–54.83 |
| n | S100P | 1081.20 / 1452.93 | 82.76 / 96.83 | 2000 / 1500 | 47.67–55.02 |
| n | S600 | 1564.66 / 2475.00 | 134.72 / 235.87 | 2100 / 1500 | 42.84–48.91 |
| s | X5 | 63.24 / 80.40 | 15.78 / 27.52 | 1500 / 996 | 50.86–55.16 |
| s | S100 | 515.41 / 603.15 | 59.36 / 68.82 | 1500 / 1000 | 49.50–55.02 |
| s | S100P | 699.10 / 831.43 | 78.27 / 91.17 | 2000 / 1500 | 47.67–55.75 |
| s | S600 | 993.98 / 1304.68 | 127.54 / 226.65 | 2100 / 1500 | 43.22–50.58 |
| m | X5 | 31.33 / 35.05 | 12.72 / 24.37 | 1500 / 996 | 52.62–58.34 |
| m | S100 | 233.41 / 250.20 | 51.82 / 64.64 | 1500 / 1000 | 49.69–56.49 |
| m | S100P | 318.25 / 344.94 | 67.70 / 85.44 | 2000 / 1500 | 46.94–55.94 |
| m | S600 | 461.02 / 519.24 | 111.34 / 211.72 | 2100 / 1500 | 42.28–52.99 |
| l | X5 | 23.78 / 25.96 | 11.23 / 21.66 | 1500 / 996 | 55.45–60.19 |
| l | S100 | 186.74 / 198.03 | 49.61 / 65.49 | 1500 / 1000 | 51.16–58.52 |
| l | S100P | 258.18 / 275.71 | 66.02 / 84.30 | 2000 / 1500 | 46.94–55.94 |
| l | S600 | 373.44 / 411.14 | 105.32 / 202.22 | 2100 / 1500 | 42.10–52.99 |
| x | X5 | 11.64 / 12.13 | 6.88 / 12.20 | 1500 / 996 | 56.87–62.39 |
| x | S100 | 97.07 / 100.41 | 39.63 / 71.38 | 1500 / 1000 | 50.24–58.50 |
| x | S100P | 136.40 / 141.39 | 53.50 / 92.47 | 2000 / 1500 | 46.94–58.69 |
| x | S600 | 183.02 / 191.59 | 81.72 / 159.31 | 2100 / 1500 | 42.66–54.66 |

<a id="boundaries"></a>
## Input requirements

eval accepts onnx, x5, s100, s100p and s600. parity uses a board backend and zero-based single-channel uint8 PNGs including padding.
