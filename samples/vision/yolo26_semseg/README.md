English | [简体中文](README_cn.md)

# YOLO26 SemSeg · ADE20K

<a id="overview"></a>
## Overview

Assign one of 150 scene classes to each pixel with [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics).

<a id="directory"></a>
## Directory structure

```text
model/          Manual artifact checks
runtime/python/ Python API and CLI
runtime/cpp/    Native inference and benchmark
conversion/     ONNX export and PTQ recipes
evaluator/      ADE20K metrics and parity
test_data/      Example image
tests/          Host regression tests
```

<a id="support-matrix"></a>
## Support matrix

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | manual | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | manual | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | manual | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | manual | nashp · .hbm |

Delivery is manual. No public URL or verified digest is available. `sha256: null (unknown)`

<a id="prerequisites"></a>
## Prerequisites

Use Python 3.10+, NumPy and OpenCV 4.x. Board inference requires the matching RDK system image and hbm_runtime. Allow disk space for the local artifact and three output images.

<a id="quickstart"></a>
## Quick start

On X5, start in samples/vision/yolo26_semseg with the matching [conversion](conversion/README.md) output in /data.

```bash
mkdir -p model/x5
cp /data/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin model/x5/
bash model/download_model.sh --target x5 --variant n
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/bus.jpg --output result
```

<a id="expected-results"></a>
## Expected results and reference measurements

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

Runtime shows median FPS over three runs with 1/2 submission threads. C++ shows aggregate FPS for 1/2 streams from in-memory BGR to class IDs, excluding file I/O. CPU and BPU governors used performance mode. Temperatures span all thermal zones sampled before and after runs.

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

Check result/canvas.png (640×640 IDs 0–149), result/labels.png (source size) and result/overlay.png (preview).

<a id="entry-points"></a>
## Entry points and integration

The following guides cover installation, Python inference, C++ benchmarking, conversion, evaluation and example inputs, in order.

[model](model/README.md) · [runtime/python](runtime/python/README.md) · [runtime/cpp](runtime/cpp/README.md) · [conversion](conversion/README.md) · [evaluator](evaluator/README.md) · [test_data](test_data/README.md)

<a id="license"></a>
## License

Repository code follows the root LICENSE. Upstream model terms are in [AGPL-3.0](conversion/UPSTREAM_NOTICE.md).
