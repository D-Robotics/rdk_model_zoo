English | [简体中文](README_cn.md)

# C++ inference

<a id="overview"></a>
## Overview

This sample uses [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) to locate palms, then estimate 21 landmarks and handedness per crop. Both networks run in the same pipeline.

<a id="directory"></a>
## Files

`inc/pipeline.hpp` exposes the models. `src/pipeline.cpp` handles geometry. `src/backend*` binds SDK tensors. `inc/cli.hpp`, `src/cli.cpp`, and `src/main.cpp` implement the executable; `run.sh` forwards arguments to `${HAND_LANDMARK_BIN:-<dir>/build/hand_landmark}`.

<a id="supported-boards"></a>
## Targets

Download the default graph pairs from OSS or compile locally. Paths are relative to `$O`. Calibration used 12 augmented views of one scene for Palm and two crops for Landmark. No public full-dataset accuracy claim is made. See the [paired evaluation protocol](../../evaluator/README.md) before considering deployment.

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

Download the default pair with `model/download.py` (see [download instructions](../../model/README.md)) or compile locally with the [conversion guide](../../conversion/README.md). Place the X5 pair under `$O/x5` as shown below. For S, select the exact target and its two HBM paths. Run the commands from the repository root. Set `RDK_TARGET` explicitly for each build. The X5 build defines `HAND_X5`. For host tests append `-DHAND_FAKE_SDK=ON` and run CTest.

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
cmake -S "$S/runtime/cpp" -B "$O/build/x5" -DRDK_TARGET=x5 -DSDK_ROOT=/usr/hobot
cmake --build "$O/build/x5" -j2
export HAND_LANDMARK_BIN="$O/build/x5/hand_landmark"
```

<a id="run"></a>
## Run

See the [download instructions](../../model/README.md). Pass both model paths and an image explicitly. Without arguments the CLI reports missing inputs or unknown hardware. For crop-only mode supply an upright hand image, omit `--palm-model` and add `--skip-palm`.

```bash
O="$HOME/hand_landmark_outputs"
S=samples/vision/hand_landmark
export HAND_LANDMARK_BIN="$O/build/x5/hand_landmark"
python3 "$S/model/download.py" --target x5 --output-dir "$O" --with-image
bash "$S/runtime/cpp/run.sh" --list-models
bash "$S/runtime/cpp/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result"
bash "$S/runtime/cpp/run.sh" --target x5 --palm-model "$O/x5/palm/palm.bin" --landmark-model "$O/x5/landmark/landmark.bin" --image "$O/hand.jpg" --output-dir "$O/result" --no-save --hand-thres 0.7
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

`hand::HandPipeline(palm_path, landmark_path)` owns two RAII sessions. An empty palm path skips detection. Call `predict(image, hand::Config{})` serially with CV_8UC3. Each stage exposes preprocess, infer, postprocess and predict. Returned vectors own their data. Destruction releases buffers and models, including on exceptions.

The 192×192 letterbox uses a continuous scale and zero padding. SSD uses two anchors per stride-8 cell and six per stride-16 cell. After sigmoid and stable greedy NMS, the wrist-to-middle-MCP vector gives θ = atan2(dx, −dy). Shift the box center half its height along this axis and take 2.6 times its longer side. Sample a 224×224 crop with inverse affine mapping, bilinear interpolation and zero padding. Process at most `--max-hands` proposals in score order before presence filtering.

Dynamic NV12 row strides use 32-byte alignment on S100/S100P and 64 bytes on S600. S600 stores each 224-byte landmark row in 256 bytes, with zero padding.

<a id="results-interpretation"></a>
## Results

Exit 0 prints a JSON array and saves `outputs/hands.json` by default. Each hand contains `hand_flag` (presence), `handedness` (Right probability), `label` (Right at ≥ 0.5, otherwise Left) and `landmarks` (21 XYZ triples). XY are source pixels from the top left, Z is relative depth scaled by ROI size / 224. Smaller Z is closer. Labels follow the MediaPipe mirrored selfie convention. Swap labels for an unmirrored camera if anatomical sides are required. An empty array means no accepted hand. Errors exit nonzero.
