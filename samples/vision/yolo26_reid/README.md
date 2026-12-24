English | [简体中文](README_cn.md)

# YOLO26 ReID · Market-1501 / MSMT17

<a id="overview"></a>
## Overview

Extract one 512-dimensional L2-normalized person descriptor from a person crop with [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics). The sample covers ten variants: `yolo26{n,s,m,l,x}-reid` trained on MSMT17 and `yolo26{n,s,m,l,x}-reid-market` fine-tuned on Market-1501. The crop is stretched directly to 448×448 with no aspect-preserving letterbox or center crop. The runtime returns one float64 unit vector shaped `(1, 512)`.

<a id="directory"></a>
## Directory structure

```text
model/          Model download and verification
runtime/python/ Python API and CLI
runtime/cpp/    Native inference and benchmark
conversion/     ONNX export and PTQ recipes
evaluator/      Market-1501 retrieval metrics and parity
test_data/      Example person crop
tests/          Host regression tests
```

<a id="support-matrix"></a>
## Support matrix

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | bayese · .bin |
| s100 | nash-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashp · .hbm |

All 40 target/variant combinations provide both Python and C++ implementations. The downloader checks the byte count and SHA-256 of each model from public OSS.

<a id="prerequisites"></a>
## Prerequisites

Use Python 3.10+, NumPy and OpenCV 4.x for the Python runtime. C++ inference requires CMake 3.16+, a C++17 compiler and OpenCV 4.x. Board inference requires the matching RDK system image, `hbm_runtime` and either the X5 or S DNN SDK. Conversion additionally needs a trusted Ultralytics YOLO26-ReID source with torch, onnx, onnxruntime and onnxslim; evaluation uses the Market-1501 dataset. Allow disk space for the local artifact and the embedding JSON output. Only `--resize-type 0` (448×448 direct stretch) is supported.

<a id="quickstart"></a>
## Quick start

On X5, run from `samples/vision/yolo26_reid`.

```bash
bash model/download_model.sh --target x5 --variant n
bash runtime/python/run.sh --target x5 --variant n --test-img test_data/person.jpg --output result
```

The command exits 0, prints the resolved target and artifact path followed by a 512-value JSON array, and writes `result/embedding.json` whose vector has unit norm. For the Market-1501 variants replace `--variant n` with `--variant n-market` and use the matching `yolo26n-reid-market...` artifact name. Add `--no-save` to print the embedding without creating `result`.

<a id="expected-results"></a>
## Expected results and reference measurements

All 40/40 target/variant combinations completed full Market-1501 evaluation (3,368 queries and 15,913 valid gallery images), the 100-crop Python/C++ parity check and the one- and two-stream board benchmarks. All 40/40 combinations keep the mAP drop below 5.0 pp (range -0.89 to +4.83 pp); no combination is quarantined. Across all 40/40 combinations the 100-crop minimum cosine similarity is at least 0.9999999999999994. The downloader checks the byte count and SHA-256 of each model from public OSS. Parity scores were recomputed from archived Python float32 and C++ float64 vectors after L2 renormalization in float64.

The Python runtime prints the resolved target and artifact path, then the embedding as a JSON array of 512 floats. `result/embedding.json` contains the same array and a trailing newline. The vector is L2-normalized in float64 after any integer dequantization; retrieval compares unit vectors by cosine similarity or squared Euclidean distance. There are no class scores, boxes or confidence thresholds.

The C++ single-image mode prints the same 512-value JSON array and, unless `--no-save` is given, writes `embedding.json` or the path passed to `--output`. The benchmark JSON is an embedding benchmark: it contains no detection-score or NMS thresholds, records `resize_type: 0`, `output_kind: "embedding"`, `outputs_per_frame: 512` and `implementation: "native_cpp_yolo26_reid"`, and reports per-stage timing statistics with aggregate throughput. `--no-save` suppresses all file writes while the result is still printed to stdout.

FP32 uses the ONNX graph compiled for each platform. Rank-1 and mAP are percentages on Market-1501; the drop is FP32 mAP minus board mAP in percentage points, so positive values are degradations. The last column is the minimum per-row Python/C++ cosine similarity over the first 100 sorted query crops.

| Variant | Platform | FP32 Rank-1 (%) | FP32 mAP (%) | Board Rank-1 (%) | Board mAP (%) | mAP drop (pp) | 100-crop min cosine |
|---|---|---|---|---|---|---|---|
| yolo26n-reid | X5 | 37.95 | 15.89 | 36.37 | 15.09 | +0.81 | 0.9999999999999996 |
| yolo26n-reid | S100 | 37.95 | 15.89 | 36.46 | 15.32 | +0.57 | 0.9999999999999996 |
| yolo26n-reid | S100P | 37.95 | 15.89 | 36.46 | 15.32 | +0.57 | 0.9999999999999996 |
| yolo26n-reid | S600 | 37.95 | 15.89 | 36.82 | 15.44 | +0.45 | 0.9999999999999996 |
| yolo26n-reid-market | X5 | 86.88 | 68.71 | 85.21 | 65.63 | +3.08 | 0.9999999999999996 |
| yolo26n-reid-market | S100 | 86.88 | 68.71 | 83.73 | 63.88 | +4.83 | 0.9999999999999996 |
| yolo26n-reid-market | S100P | 86.88 | 68.71 | 83.73 | 63.88 | +4.83 | 0.9999999999999996 |
| yolo26n-reid-market | S600 | 86.88 | 68.71 | 83.94 | 63.94 | +4.77 | 0.9999999999999994 |
| yolo26s-reid | X5 | 37.92 | 15.79 | 38.00 | 16.28 | -0.49 | 0.9999999999999996 |
| yolo26s-reid | S100 | 37.92 | 15.79 | 38.00 | 16.52 | -0.73 | 0.9999999999999996 |
| yolo26s-reid | S100P | 37.92 | 15.79 | 38.00 | 16.52 | -0.73 | 0.9999999999999996 |
| yolo26s-reid | S600 | 37.92 | 15.79 | 38.24 | 16.52 | -0.73 | 0.9999999999999994 |
| yolo26s-reid-market | X5 | 89.55 | 73.97 | 87.92 | 71.17 | +2.80 | 0.9999999999999996 |
| yolo26s-reid-market | S100 | 89.55 | 73.97 | 87.83 | 70.92 | +3.05 | 0.9999999999999996 |
| yolo26s-reid-market | S100P | 89.55 | 73.97 | 87.83 | 70.92 | +3.05 | 0.9999999999999996 |
| yolo26s-reid-market | S600 | 89.55 | 73.97 | 87.80 | 70.90 | +3.07 | 0.9999999999999996 |
| yolo26m-reid | X5 | 35.63 | 15.44 | 35.60 | 15.60 | -0.16 | 0.9999999999999994 |
| yolo26m-reid | S100 | 35.63 | 15.44 | 36.02 | 15.79 | -0.35 | 0.9999999999999996 |
| yolo26m-reid | S100P | 35.63 | 15.44 | 36.02 | 15.79 | -0.35 | 0.9999999999999996 |
| yolo26m-reid | S600 | 35.63 | 15.44 | 35.66 | 15.76 | -0.32 | 0.9999999999999996 |
| yolo26m-reid-market | X5 | 90.17 | 75.37 | 88.78 | 71.16 | +4.20 | 0.9999999999999996 |
| yolo26m-reid-market | S100 | 90.17 | 75.37 | 88.15 | 70.59 | +4.78 | 0.9999999999999996 |
| yolo26m-reid-market | S100P | 90.17 | 75.37 | 88.15 | 70.59 | +4.78 | 0.9999999999999996 |
| yolo26m-reid-market | S600 | 90.17 | 75.37 | 87.68 | 70.58 | +4.79 | 0.9999999999999996 |
| yolo26l-reid | X5 | 44.27 | 20.50 | 44.83 | 20.61 | -0.12 | 0.9999999999999996 |
| yolo26l-reid | S100 | 44.27 | 20.50 | 44.09 | 20.59 | -0.10 | 0.9999999999999996 |
| yolo26l-reid | S100P | 44.27 | 20.50 | 44.09 | 20.59 | -0.10 | 0.9999999999999996 |
| yolo26l-reid | S600 | 44.27 | 20.50 | 44.15 | 20.59 | -0.10 | 0.9999999999999996 |
| yolo26l-reid-market | X5 | 91.60 | 78.41 | 91.24 | 77.08 | +1.33 | 0.9999999999999996 |
| yolo26l-reid-market | S100 | 91.60 | 78.41 | 91.12 | 76.98 | +1.43 | 0.9999999999999996 |
| yolo26l-reid-market | S100P | 91.60 | 78.41 | 91.12 | 76.98 | +1.43 | 0.9999999999999996 |
| yolo26l-reid-market | S600 | 91.60 | 78.41 | 91.30 | 77.00 | +1.41 | 0.9999999999999996 |
| yolo26x-reid | X5 | 38.54 | 17.45 | 38.60 | 17.87 | -0.42 | 0.9999999999999996 |
| yolo26x-reid | S100 | 38.54 | 17.45 | 39.58 | 18.33 | -0.89 | 0.9999999999999996 |
| yolo26x-reid | S100P | 38.54 | 17.45 | 39.58 | 18.33 | -0.89 | 0.9999999999999996 |
| yolo26x-reid | S600 | 38.54 | 17.45 | 39.43 | 18.27 | -0.82 | 0.9999999999999996 |
| yolo26x-reid-market | X5 | 90.50 | 76.41 | 90.11 | 75.17 | +1.25 | 0.9999999999999996 |
| yolo26x-reid-market | S100 | 90.50 | 76.41 | 89.58 | 74.97 | +1.44 | 0.9999999999999994 |
| yolo26x-reid-market | S100P | 90.50 | 76.41 | 89.58 | 74.97 | +1.44 | 0.9999999999999994 |
| yolo26x-reid-market | S600 | 90.50 | 76.41 | 89.52 | 74.94 | +1.47 | 0.9999999999999996 |

HRT FPS is the board runtime throughput measured with `hrt_model_exec` for 1 / 2 streams. C++ E2E FPS is the aggregate throughput for 1 / 2 independent streams from in-memory BGR to normalized embedding, excluding file I/O. CPU / BPU frequencies are the sysfs values recorded during the runs; temperature ranges span all thermal zones sampled before and after runs.

| Variant | Platform | HRT FPS (1 / 2) | C++ E2E FPS (1 / 2) | CPU / BPU (MHz) | Temperature (°C) |
|---|---|---|---|---|---|
| yolo26n-reid | X5 | 235.01 / 252.16 | 156.00 / 252.66 | 1500 / 996 | 47.93–53.84 |
| yolo26n-reid | S100 | 1627.38 / 2991.41 | 651.25 / 923.72 | 1500 / 1000 | 48.03–51.88 |
| yolo26n-reid | S100P | 2076.50 / 3623.78 | 799.50 / 1246.14 | 2000 / 1500 | 45.47–50.60 |
| yolo26n-reid | S600 | 2356.68 / 4123.54 | 880.27 / 1508.00 | 2100 / 1500 | 41.64–44.64 |
| yolo26n-reid-market | X5 | 233.12 / 250.43 | 155.38 / 250.87 | 1500 / 996 | 52.43–55.99 |
| yolo26n-reid-market | S100 | 1757.14 / 3204.72 | 635.91 / 966.47 | 1500 / 1000 | 48.03–51.88 |
| yolo26n-reid-market | S100P | 2162.75 / 3639.61 | 824.22 / 1269.32 | 2000 / 1500 | 41.79–47.85 |
| yolo26n-reid-market | S600 | 2415.40 / 4357.01 | 897.05 / 1528.73 | 2100 / 1500 | 41.46–44.27 |
| yolo26s-reid | X5 | 127.87 / 132.87 | 100.10 / 132.87 | 1500 / 996 | 52.43–56.33 |
| yolo26s-reid | S100 | 1033.82 / 1441.71 | 522.94 / 969.67 | 1500 / 1000 | 48.03–51.15 |
| yolo26s-reid | S100P | 1333.16 / 1920.93 | 662.26 / 1228.58 | 2000 / 1500 | 43.26–49.13 |
| yolo26s-reid | S600 | 1613.48 / 2634.04 | 766.90 / 1412.47 | 2100 / 1500 | 41.64–44.64 |
| yolo26s-reid-market | X5 | 126.57 / 131.47 | 99.38 / 131.46 | 1500 / 996 | 52.82–56.53 |
| yolo26s-reid-market | S100 | 1075.78 / 1550.77 | 538.60 / 994.01 | 1500 / 1000 | 47.30–51.15 |
| yolo26s-reid-market | S100P | 1363.91 / 2030.42 | 668.99 / 1245.17 | 2000 / 1500 | 42.53–48.40 |
| yolo26s-reid-market | S600 | 1741.55 / 2971.99 | 792.27 / 1446.82 | 2100 / 1500 | 40.91–44.17 |
| yolo26m-reid | X5 | 71.98 / 73.57 | 62.30 / 73.45 | 1500 / 996 | 53.40–57.36 |
| yolo26m-reid | S100 | 541.60 / 637.12 | 361.23 / 635.70 | 1500 / 1000 | 47.30–51.70 |
| yolo26m-reid | S100P | 711.71 / 860.84 | 466.33 / 856.56 | 2000 / 1500 | 45.47–50.60 |
| yolo26m-reid | S600 | 990.49 / 1292.59 | 581.53 / 1125.09 | 2100 / 1500 | 39.81–43.33 |
| yolo26m-reid-market | X5 | 72.21 / 73.84 | 62.47 / 73.70 | 1500 / 996 | 50.81–56.04 |
| yolo26m-reid-market | S100 | 558.49 / 661.48 | 366.49 / 655.75 | 1500 / 1000 | 45.83–49.68 |
| yolo26m-reid-market | S100P | 733.34 / 895.05 | 469.41 / 880.53 | 2000 / 1500 | 45.47–50.60 |
| yolo26m-reid-market | S600 | 1026.44 / 1351.37 | 599.40 / 1140.02 | 2100 / 1500 | 41.28–44.25 |
| yolo26l-reid | X5 | 49.34 / 50.11 | 44.62 / 50.04 | 1500 / 996 | 53.70–57.51 |
| yolo26l-reid | S100 | 431.38 / 491.86 | 306.31 / 490.96 | 1500 / 1000 | 45.83–49.68 |
| yolo26l-reid | S100P | 567.25 / 662.98 | 398.15 / 661.14 | 2000 / 1500 | 41.05–47.66 |
| yolo26l-reid | S600 | 783.09 / 965.40 | 503.86 / 973.16 | 2100 / 1500 | 39.08–42.04 |
| yolo26l-reid-market | X5 | 49.96 / 50.74 | 45.08 / 50.67 | 1500 / 996 | 53.84–57.60 |
| yolo26l-reid-market | S100 | 431.43 / 490.90 | 306.25 / 487.58 | 1500 / 1000 | 45.09–49.68 |
| yolo26l-reid-market | S100P | 565.47 / 652.54 | 394.88 / 649.43 | 2000 / 1500 | 41.79–47.66 |
| yolo26l-reid-market | S600 | 782.02 / 962.22 | 504.36 / 971.63 | 2100 / 1500 | 37.06–42.96 |
| yolo26x-reid | X5 | 26.42 / 26.64 | 25.00 / 26.65 | 1500 / 996 | 53.84–58.29 |
| yolo26x-reid | S100 | 229.12 / 245.36 | 187.96 / 245.14 | 1500 / 1000 | 45.83–51.88 |
| yolo26x-reid | S100P | 319.03 / 345.08 | 256.07 / 344.46 | 2000 / 1500 | 45.47–50.60 |
| yolo26x-reid | S600 | 431.19 / 479.45 | 329.17 / 642.88 | 2100 / 1500 | 40.18–43.24 |
| yolo26x-reid-market | X5 | 26.51 / 26.73 | 25.09 / 26.73 | 1500 / 996 | 48.37–57.07 |
| yolo26x-reid-market | S100 | 227.42 / 243.61 | 187.22 / 243.56 | 1500 / 1000 | 45.83–49.68 |
| yolo26x-reid-market | S100P | 312.18 / 338.06 | 253.33 / 337.77 | 2000 / 1500 | 44.73–50.60 |
| yolo26x-reid-market | S600 | 425.26 / 474.63 | 327.28 / 638.48 | 2100 / 1500 | 40.18–43.52 |

<a id="entry-points"></a>
## Entry points and integration

The following guides cover model downloads, Python inference, C++ benchmarking, conversion, evaluation and example inputs, in order.

[model](model/README.md) · [runtime/python](runtime/python/README.md) · [runtime/cpp](runtime/cpp/README.md) · [conversion](conversion/README.md) · [evaluator](evaluator/README.md)

<a id="license"></a>
## License

Repository code follows the root LICENSE. Upstream model terms are in [AGPL-3.0](conversion/UPSTREAM_NOTICE.md). Model checkpoints, datasets and compiled artifacts are not included in this repository.
