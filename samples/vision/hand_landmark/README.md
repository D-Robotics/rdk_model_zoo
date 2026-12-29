English | [简体中文](README_cn.md)

# Hand landmarks

<a id="overview"></a>
## Overview

This sample estimates 21 points from the wrist to the fingertips of each visible hand. The joint positions can drive gesture recognition, XR/AR interaction and robot teleoperation.

A palm detector locates each hand and estimates its orientation. A second model reads the rotated crop, regresses 21 points and predicts handedness. Each point combines 2D image coordinates with relative depth.

- **Source** — [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker), [v1 model bundle](conversion/UPSTREAM_NOTICE.md)
- **Boards** — RDK X5, S100, S100P and S600
- **Runtimes** — Python and C++

<a id="directory"></a>
## Files

```text
hand_landmark/
├── model/            # Paired downloads and SHA-256 checksums
├── runtime/python/   # Python CLI and inference classes
├── runtime/cpp/      # C++ API, SDK bindings and CMake build
├── conversion/       # ONNX export, calibration and compilation
├── test_data/        # Example image and input instructions
├── evaluator/        # Board benchmarks and paired accuracy evaluation
└── tests/            # Host tests for geometry, CLI and SDK adapters
```

<a id="support-matrix"></a>
## Supported configurations

Download both models for the same board or compile them locally. Paths below are relative to `$O`.

| Target | OE / march | Palm | Landmark | Runtime |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="prerequisites"></a>
## Requirements

- Use the RDK Ubuntu 22.04 or 24.04 image and SDK for your board.
- For Python, use Python 3.10+, NumPy, OpenCV 4 and the board’s `hbm_runtime`. The downloader needs PyYAML.
- For C++, install CMake ≥ 3.16, a C++17 compiler and OpenCV 4 development files.

<a id="quickstart"></a>
## Quick start

From the repository root on X5, download the model pair and MediaPipe photo, then run inference. The downloader checks all three SHA-256 hashes.

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result"
```

<a id="expected-results"></a>
## Output and skeleton

On success the CLI exits with 0 and prints a JSON array. Open `$O/result/hands.json` to inspect each hand’s 21 XYZ triples, presence and handedness. An empty array means no hand passed the thresholds.

Connect the indices below to draw the skeleton on the input photo. See [board latency and throughput](evaluator/README.md#reference-results) for all four targets.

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

- [Models](model/README.md) — downloads, filenames and checksums
- [Python](runtime/python/README.md) — CLI, stage interfaces and integration
- [C++](runtime/cpp/README.md) — build, run and resource lifetime
- [Conversion](conversion/README.md) — export, calibrate and compile
- [Inputs](test_data/README.md) — sample photo and custom images
- [Evaluation](evaluator/README.md) — board performance and paired FP32 comparisons

<a id="license"></a>
## License

The sample code uses the repository [Apache-2.0 license](../../../LICENSE). See the [MediaPipe notices](conversion/UPSTREAM_NOTICE.md) for the model license and redistribution terms.
