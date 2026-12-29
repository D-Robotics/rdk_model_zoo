English | [简体中文](README_cn.md)

# C++ inference

<a id="overview"></a>
## Overview

Use `hand::HandPipeline` to extract 21 points per hand from a BGR image. These points support gesture recognition, XR/AR interaction and robot teleoperation.

`PalmDetector` finds the rotated hand regions. `HandLandmark` processes each aligned crop and predicts 2D image points, relative depth and handedness.

- **Source** — [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- **C++** — RDK X5, S100, S100P and S600
- **Python** — [Python runtime](../python/README.md) on the same boards

<a id="directory"></a>
## Files

- `inc/pipeline.hpp` and `src/pipeline.cpp` define the API and implement both stages.
- `src/backend.hpp` binds tensors through `backend_x5.cpp` or `backend_s.cpp`.
- `inc/cli.hpp`, `src/cli.cpp` and `src/main.cpp` handle arguments, image loading and JSON output.
- `run.sh` launches `HAND_LANDMARK_BIN` or defaults to `build/hand_landmark` under this directory.

<a id="supported-boards"></a>
## Targets

Use the [downloaded pair](../../model/README.md) or [compile both graphs](../../conversion/README.md) for the build target. Paths are relative to `$O`.

| Target | OE / march | Palm | Landmark | Runtime |
| --- | --- | --- | --- | --- |
| x5 | 1.2.8 / bayes-e | x5/palm/palm.bin | x5/landmark/landmark.bin | Python, C++ |
| s100 | 3.7.0 / nash-e | s100/palm/palm.hbm | s100/landmark/landmark.hbm | Python, C++ |
| s100p | 3.7.0 / nash-m | s100p/palm/palm.hbm | s100p/landmark/landmark.hbm | Python, C++ |
| s600 | 3.7.0 / nash-p | s600/palm/palm.hbm | s600/landmark/landmark.hbm | Python, C++ |

<a id="dependencies"></a>
## Dependencies

Use CMake ≥ 3.16, C++17, OpenCV 4 development files and SDK headers and libraries under `SDK_ROOT/include` and `SDK_ROOT/lib`. X5 uses libdnn and S uses libdnn with libhbucp.

<a id="build"></a>
## Build

Build from the repository root. Set `RDK_TARGET` and a separate build directory for each board. X5 defines `HAND_X5` to select HB-DNN.

For offline host tests, append `-DHAND_FAKE_SDK=ON` to the configure command in a separate build directory. Run `ctest --output-on-failure` there after building.

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
cmake -S "$S/runtime/cpp" -B "$O/build/x5" -DRDK_TARGET=x5 -DSDK_ROOT=/usr/hobot
cmake --build "$O/build/x5" -j2
export HAND_LANDMARK_BIN="$O/build/x5/hand_landmark"
```

<a id="run"></a>
## Run

From the repository root on X5, [download both graphs](../../model/README.md) and the photo.

For a [local build](../../conversion/README.md), use your own model files and image. On S-series boards, change the target and both paths to the matching `.hbm` files.

- Specify `--image` and both model paths for a full frame.
- For an upright single-hand crop, replace `--palm-model FILE` with `--skip-palm`.

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
export HAND_LANDMARK_BIN="$O/build/x5/hand_landmark"
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
bash "$S/runtime/cpp/run.sh" --list-models
bash "$S/runtime/cpp/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result"
bash "$S/runtime/cpp/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" \
  --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" \
  --output-dir "$O/result" --no-save --hand-thres 0.7
```

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | auto, x5, s100, s100p, s600 |
| `--palm-model` | path | `null` | Detector file |
| `--landmark-model` | path | `null` | Landmark file |
| `--image` | path | `null` | JPEG or PNG |
| `--score-thres` | float | `0.5` | Minimum palm score |
| `--nms-thres` | float | `0.3` | Suppress above this IoU |
| `--hand-thres` | float | `0.5` | Minimum presence |
| `--max-hands` | int | `2` | Positive proposal cap |
| `--output-dir` | path | `outputs` | JSON directory |
| `--skip-palm` | flag | `false` | Use full oriented crop |
| `--no-save` | flag | `false` | Print only |
| `--list-models` | flag | `false` | List supported model pairs |
| `--dry-run` | flag | `false` | Preview without loading SDK |

Separate options and values with spaces. The runtime target must match the build and the local board.

<a id="interface-lifecycle"></a>
## API and lifetime

`hand::HandPipeline(palm_path, landmark_path)` loads both graphs. An empty palm path selects crop-only mode.

Call `predict(image, hand::Config{})` serially with `CV_8UC3` BGR images.

Each stage exposes `preprocess`, `infer`, `postprocess` and `predict`. Returned vectors own their data. RAII releases buffers and models on destruction, including exception unwinding.

1. Fit the frame into 192×192 with a continuous scale and black padding. SSD uses two anchors per stride-8 cell and six per stride-16 cell.
2. Apply sigmoid and stable greedy NMS. Keep up to `--max-hands` palms in descending score order before presence filtering.
3. For the wrist-to-middle-MCP vector, compute clockwise radians `θ = atan2(dx, −dy)`. Shift the center half a box height along that vector and set the crop side to 2.6 times the longer box side.
4. Sample the 224×224 crop by inverse affine mapping with bilinear interpolation and black padding. Use the same matrix to project the 21 XY pairs back to the source.

Dynamic NV12 row strides use 32-byte alignment on S100/S100P and 64 bytes on S600. S600 stores each 224-byte landmark row in 256 bytes, with zero padding.

<a id="results-interpretation"></a>
## Results

Successful inference prints a JSON array and exits with 0. The default file is `outputs/hands.json`. The example writes `$O/result/hands.json`.

| Field | Meaning |
| --- | --- |
| `hand_flag` | Hand presence probability |
| `handedness` | Right-hand probability |
| `label` | `Right` at `handedness ≥ 0.5`, otherwise `Left` |
| `landmarks` | 21 floating-point XYZ triples in [skeleton order](../../README.md#expected-results) |

XY are pixels from the top-left corner of the source image. Relative Z is scaled by the ROI side divided by 224. Smaller Z is closer to the camera.

Labels follow MediaPipe’s mirrored selfie convention. Swap labels for anatomical sides on unmirrored images.

An empty array means no hand passed the thresholds. Errors return a nonzero exit code.
