English | [简体中文](README_cn.md)

# RTMPose C++

<a id="overview"></a>
## Overview

Use `pose::RTMPose` for C++17 inference with X5 DNN or S-series UCP. Each call returns the keypoints for one hand or person.

<a id="directory"></a>
## Directory

- `inc/pose.hpp` and `src/pose.cpp` define the model interface and manage SDK resources.
- `inc/cli.hpp` and `src/cli.cpp` handle options and output.
- `CMakeLists.txt` builds the executable from `src/main.cpp`. `run.sh` launches it.

<a id="supported-boards"></a>
## Board builds

| Target | march | opset | NV12 | File |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="dependencies"></a>
## Dependencies

- **Build tools** — CMake ≥ 3.16, GCC 11+ and OpenCV 4 development packages (`core`, `imgproc`, `imgcodecs`)
- **X5** — `dnn/hb_dnn.h`, `dnn/hb_sys.h` and libdnn 1.24.5
- **S series** — `hobot/dnn/hb_dnn.h`, `hobot/hb_ucp.h`, libdnn and libhbucp 3.13.6

<a id="build"></a>
## Build

Run from the repository root on the board. Set `RDK_TARGET` explicitly and replace `x5` in the build path and `RTMPOSE_BIN` for S-series boards. Only X5 defines `RTMPOSE_X5`.

```bash
export D="$HOME/rtmpose-work"
cmake -S samples/vision/rtmpose/runtime/cpp -B "$D/cpp-x5" -DRDK_TARGET=x5 -DSDK_INCLUDE=/usr/include -DSDK_LIB=/usr/hobot/lib
cmake --build "$D/cpp-x5" -j2
export RTMPOSE_BIN="$D/cpp-x5/rtmpose"
```

<a id="run"></a>
## Run

Run from the repository root with `--model-path` and `--image`. By default the CLI detects the board and treats the whole frame as one region.

- **X5** — [Compile the BIN](../../conversion/README.md) and copy it to the path below.
- **S series** — [Download the HBM](../../model/README.md) and substitute the board ID and model path, for example `s100` and `$D/models/rtmpose_body_17_s100.hbm`. Also update `RTMPOSE_BIN` in both blocks.

### Check two boxes without inference

```bash
bash samples/vision/rtmpose/runtime/cpp/run.sh --target x5 --dry-run --bbox '[[48,390,245,905],[221,400,345,860]]'
```

### Print a full-frame prediction

```bash
export D="$HOME/rtmpose-work"
export RTMPOSE_BIN="$D/cpp-x5/rtmpose"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/cpp/run.sh --image datasets/coco/assets/bus.jpg --model-path "$MODEL" --no-save
```

### Draw keypoints for one person

```bash
export D="$HOME/rtmpose-work"
export RTMPOSE_BIN="$D/cpp-x5/rtmpose"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/cpp/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

<a id="parameters"></a>
## Parameters

Use separate option and value tokens. `--list-models` lists this build target.

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | Detect board or select x5, s100, s100p, s600 |
| `--variant` | str | `body-17` | body-17, hand-21, wholebody-133 |
| `--model-path` | path | `null` | Required compiled file |
| `--image` | path | `null` | Required source image |
| `--bbox` | str | `null` | Full frame, xyxy CSV, nested JSON array or .json path |
| `--score-thres` | float | `0.3` | Draw scores ≥ threshold. Set the threshold in [0,1]. |
| `--output-dir` | path | `outputs` | Destination for pose.png |
| `--no-save` | flag | `false` | Print only |
| `--list-models` | flag | `false` | List supported profiles for this build target |
| `--dry-run` | flag | `false` | Check arguments without inference |

<a id="interface-lifecycle"></a>
## API and lifetime

Construct one `pose::RTMPose(path,target,variant)` per worker with a concrete target. Call `predict(bgr,box)` serially or use the stages below.

RAII releases tasks, buffers and the graph. `Prepared`, `Heads` and `Result` own their data and remain valid after the model is destroyed.

1. **`preprocess`** fits the box to the model aspect ratio and expands it by 1.25 about its center. It samples uint8 HWC BGR with bilinear interpolation and black borders, returning NV12 and the inverse affine transform.
   - **NV12 layout** — X5 packs Y followed by UV. S-series graphs take separate Y `(1,H,W,1)` and UV `(1,H/2,W/2,2)` tensors.
2. **`infer`** uploads the planes and dequantizes int16/int32 heads with SCALE. After removing any X5 trailing singleton, `Heads` holds two float32 matrices of size `K × 2W` and `K × 2H`.
3. **`postprocess`** takes the first maximum on each axis and divides its index by 2. It maps crop coordinates back to source pixels in float64 and returns float32 triples without softmax.

<a id="results-interpretation"></a>
## Results

A successful run exits with code 0 and prints one `K × 3` JSON array per box, in input order. Errors return a nonzero exit code.

- **`x`, `y`** are source pixel coordinates, with no clipping at the image boundary.
- **`score`** is the smaller of the two raw SimCC peaks. It can be negative or exceed 1.
- **`pose.png`** shows yellow points at or above `--score-thres`. Drawing rounds to the nearest integer, with ties to even. The threshold leaves JSON unchanged.

The CLI writes `model_sha256` to stderr so stdout contains only predictions.
