English | [简体中文](README_cn.md)

# Hand Landmark (21-Point Hand Keypoint Estimation)

<a id="overview"></a>
## Overview

**Hand Landmark Estimation** localizes 21 anatomical joints per hand (wrist, knuckles, and fingertips) together with handedness from a single image. It serves gesture recognition, XR/AR interaction, and dexterous robot teleoperation on edge devices.

This sample uses a classic **two-stage palm-detector + landmark-regressor** pipeline: Stage 1 locates each palm and estimates its orientation to extract an upright rotated crop; Stage 2 regresses 21 2D/relative-Z keypoints and handedness on the aligned crop for consistent accuracy across arbitrary hand rotations.

- **Two-stage pipeline**: 192×192 palm detection + 224×224 landmark regression, supporting multi-hand inference (up to 2 hands by default).
- **Boards & runtimes**: Python and C++ BPU inference across RDK X5, S100, S100P, and S600.
- **Official source**: [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) ([v1 model bundle notice](conversion/UPSTREAM_NOTICE.md))

<a id="directory"></a>
## Directory

```text
hand_landmark/
├── model/            # Paired downloads and SHA-256 checksums
├── runtime/
│   ├── python/       # Python CLI and two-stage pipeline classes
│   └── cpp/          # C++ API, SDK bindings, and CMake build
├── conversion/       # ONNX export, calibration, and OE compilation
├── evaluator/        # FreiHAND accuracy and board throughput benchmarks
├── test_data/        # Sample image retrieval and input instructions
└── tests/            # Geometry, CLI, and simulated SDK host tests
```

<a id="support-matrix"></a>
## Support matrix

Download or locally compile a matching `palm` + `landmark` pair for your board. Paths below are relative to `$O`:

| Target | OE / march | Palm detector | Landmark regressor | Runtime |
| --- | --- | --- | --- | --- |
| `x5` | 1.2.8 / bayes-e | `x5/palm/palm.bin` | `x5/landmark/landmark.bin` | Python / C++ |
| `s100` | 3.7.0 / nash-e | `s100/palm/palm.hbm` | `s100/landmark/landmark.hbm` | Python / C++ |
| `s100p` | 3.7.0 / nash-m | `s100p/palm/palm.hbm` | `s100p/landmark/landmark.hbm` | Python / C++ |
| `s600` | 3.7.0 / nash-p | `s600/palm/palm.hbm` | `s600/landmark/landmark.hbm` | Python / C++ |

<a id="prerequisites"></a>
## Prerequisites

- **Board & OS**: Matching RDK Ubuntu 22.04 or 24.04 image with board DNN/UCP SDK.
- **Python**: Python 3.10+, NumPy, OpenCV 4, board `hbm_runtime`, plus PyYAML for downloads.
- **C++**: CMake ≥ 3.16, C++17 compiler, and OpenCV 4 development files.

<a id="quickstart"></a>
## Quick start

From the repository root on RDK X5, download the paired models and MediaPipe sample photo and run inference (all three SHA-256 hashes are verified automatically):

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark

# 1. Download paired palm + landmark models and sample photo
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image

# 2. Run Python two-stage hand landmark estimation
bash "$S/runtime/python/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result"
```

<a id="expected-results"></a>
## Expected results

On success the CLI exits with code 0, prints a JSON array, and saves `$O/result/hands.json` containing 21 `(x, y, z)` coordinates, presence probability, and handedness per detected hand (empty array if no hand passes threshold).

Connect the indices below to draw the hand skeleton on the source image. See [board latency and throughput tables](evaluator/README.md#reference-results) across all four targets, and [FreiHAND accuracy evaluation commands](evaluator/README.md#command) for FP32-vs-board comparison.

| Region | Connected indices |
| --- | --- |
| Palm | 0–5–9–13–17–0 |
| Thumb | 0–1–2–3–4 |
| Index | 5–6–7–8 |
| Middle | 9–10–11–12 |
| Ring | 13–14–15–16 |
| Little | 17–18–19–20 |

<a id="entry-points"></a>
## Entry points

- [Model download](model/README.md) — paired download commands, file paths, and SHA-256 hashes.
- [Python runtime](runtime/python/README.md) — CLI flags, three-stage interfaces, and integration examples.
- [C++ runtime](runtime/cpp/README.md) — CMake build, execution, and resource lifetime management.
- [Model conversion](conversion/README.md) — ONNX export, calibration, and OE compilation recipes.
- [Evaluation](evaluator/README.md) — board latency/throughput tables and FreiHAND accuracy comparisons.
- [Sample inputs](test_data/README.md) — sample photo and custom hand image notes.

<a id="license"></a>
## License

Sample code follows the repository [Apache-2.0 license](../../../LICENSE); see the [MediaPipe notices](conversion/UPSTREAM_NOTICE.md) for model license and redistribution terms.
