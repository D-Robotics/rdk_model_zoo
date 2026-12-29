English | [简体中文](README_cn.md)

# YOLOv5 native C++ runtime

- `src/main.cpp` constructs the model, calls `predict` and hands the result to the CLI. `inc/cli.hpp` and `src/cli.cpp` handle arguments, tensor dumps and rendering.
- `inc/detect.hpp` and `src/detect.cpp` define the detector. Tensor validation, decoding and S dequantization are SDK-independent. Compile-time guards select X5 HB-DNN or S UCP.
- `src/segment.cpp` uses the private `src/backend.hpp` and `src/backend.cpp` for segmentation. `src/segment_cli.cpp` handles mask output and uses `src/benchmark.hpp` for timing.
- `launcher.py` resolves manifest entries through `samples.vision.yolov5.runtime.python.cli`. The binary uses SDK metadata to determine tensor layouts.

<a id="overview"></a>
## C++ inference

Run YOLOv5 detection with the X5 HB-DNN or S UCP adapter. The native application prepares NV12 input, decodes three detection heads and saves an annotated image.

<a id="directory"></a>
## Directory structure

```text
cpp/
├── inc/  # detect.hpp, segment.hpp (models), cli.hpp (CLI)
├── src/  # main.cpp, cli.cpp, detect.cpp, segment.cpp, segment_cli.cpp
│         # backend.hpp, backend.cpp, benchmark.hpp
├── CMakeLists.txt  # Explicit-target build
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── launcher.py  # Python script
└── run.sh  # Run the sample
```

<a id="supported-boards"></a>
## Supported boards

| Board | Artifact | SDK and input |
| --- | --- | --- |
| X5 | Published 640×640 `.bin` variant | X5 DNN SDK, compact NV12 |
| S100 | `x-672` `.hbm` | S100 UCP/DNN SDK, split NV12 |
| S600 | `x-672` `.hbm` | S600 UCP/DNN SDK, split NV12 |

The table lists detection artifacts. [Instance segmentation](#segment-v7) also supports S100P with a 640×640 split NV12 HBM and the S100P UCP/DNN SDK. Run the launcher on the matching board and follow the [evaluator guide](../../evaluator/README.md) for accuracy and performance measurements.

Each backend is compiled for exactly one target and the resulting binary refuses
a `--target` that differs from its compiled identity (see
[Interface and lifecycle](#interface-lifecycle)), because the S alignment macros
differ between S600 and the rest.

<a id="dependencies"></a>
## Dependencies

- CMake ≥ 3.16 and a C++17 compiler.
- OpenCV development headers and libraries.
- Horizon DNN headers under `/usr/hobot/include` and libraries under
  `/usr/hobot/lib`; the S target additionally links `hbucp`.
- The shared C++ helpers in `utils/c_utils` (`preprocess`, `postprocess`,
  `nn_math`), referenced by relative path in the CMake target.
- The launcher never installs packages, downloads a model, or reads the board
  identity: `--help`, `--list-models` and `--dry-run` run without an SDK.

<a id="build"></a>
## Build

Set `-DRDK_TARGET=x5`, `s100`, `s100p` or `s600`. CMake also accepts `YOLOV5_TARGET` for compatibility with the commands below. If you supply both variables, their values must match. Configuration rejects `auto` and unknown boards without reading `/sys/class/boardinfo`.

```bash
# cwd: repository root
cmake -S samples/vision/yolov5/runtime/cpp -B samples/vision/yolov5/runtime/cpp/build/x5 -DYOLOV5_TARGET=x5
cmake --build samples/vision/yolov5/runtime/cpp/build/x5 --parallel

cmake -S samples/vision/yolov5/runtime/cpp -B samples/vision/yolov5/runtime/cpp/build/s100 -DYOLOV5_TARGET=s100
cmake --build samples/vision/yolov5/runtime/cpp/build/s100 --parallel
```

One `src/detect.cpp` serves every target: the selected
backend is a compile-time guard, and CMake defines both the SoC alignment macro
(`SOC_S600` / `SOC_S100` / `SOC_S100P`) and `YOLOV5_TARGET_NAME` used at
runtime to reject a mismatching `--target`. Expect a `yolov5_cpp` binary in the
selected build directory.

<a id="run"></a>
## Run

Prerequisite: the model artifact prepared by
[`model/download.sh`](../../model/README.md) and the launcher's identity gate.

```bash
# cwd: repository root
# inspect the resolved publication fact without touching board or SDK
samples/vision/yolov5/runtime/cpp/run.sh --dry-run --target x5

# real run: exact asset id plus an external path, on a matching board
samples/vision/yolov5/runtime/cpp/run.sh --target x5 \
  --asset-id x5:yolov5:yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin \
  --model-path /absolute/yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin \
  --test-img /absolute/bus.jpg --dump-dir /tmp/yolov5-x5-dump

# S split-NV12 build
samples/vision/yolov5/runtime/cpp/run.sh --target s100 \
  --asset-id s:yolov5:s100/yolov5x_672x672_nv12.hbm \
  --dump-dir /tmp/yolov5-s100-dump
```

`--list-models --target <t>` prints the published assets for a target. An
external `--model-path` is accepted only together with the exact `--asset-id`
from the manifest. Expect `result.jpg` (or `--output <file>`) plus, when
`--dump-dir` is given, a `manifest.json` and one raw file per tensor.

<a id="segment-v7"></a>
### YOLOv5 v7 instance segmentation

X5, S100, S100P and S600 use a 640×640 segmentation protocol. Prepare
`model/<target>/yolov5n-seg.bin` (X5) or `yolov5n-seg.hbm` (S series)
using the [download guide](../../model/README.md#segment-preparation) or [compile locally](../../conversion/README.md).

```bash
samples/vision/yolov5/runtime/cpp/run.sh --task segment --target x5 --dry-run
samples/vision/yolov5/runtime/cpp/run.sh --task segment --target s100 --variant n-v7.0 --model-path /absolute/yolov5n-seg.hbm --test-img /absolute/bus.jpg
```

- Select `--task segment` (alias `seg`) and `--variant {n,s,m,l,x}-v7.0` (default `n-v7.0`). A standalone `--model-path` is sufficient. `--asset-id` applies to published detectors.
- Use `--resize-type 1` (letterbox), priority 0 and BPU core -1. Score and NMS thresholds default to 0.25 and 0.45. `--max-det` defaults to 100.
- `--dump-dir` writes `instances.json` and one binary ROI PNG per instance. `--no-save` skips image and mask output.

`YoloV5Segment.predict` chains three stages.

1. `preprocess` converts uint8 BGR to 640×640 NV12 with centered letterbox padding of 114.
2. `infer` binds float32 NHWC outputs by shape. The three anchor heads have 80, 40 and 20 square grids with 351 channels each. The prototype is 160×160×32.
3. `postprocess` returns original-image XYXY boxes, class IDs, scores and uint8 binary ROI masks. The CLI saves a mask overlay by default.

Run a one- or two-stream benchmark for stage latency, end-to-end latency
and aggregate throughput.

```bash
samples/vision/yolov5/runtime/cpp/run.sh --task segment --target s100 --benchmark --pipeline-streams 2 --warmup 20 --runs 200 --rounds 3 --benchmark-json /tmp/benchmark.json --no-save
```

`--opencv-threads` defaults to 0 (all online CPUs). `--no-save` skips
image and instance dumps. An explicitly requested benchmark JSON is still written.

<a id="parameters"></a>
## Parameters

| Parameter | Default | Description |
| --- | --- | --- |
| `--task` | `detect` | `detect`, `segment` (alias `seg`) |
| `--max-det` | `100` | Segmentation instance limit |
| `--resize-type` | `1` | Letterbox |
| `--no-save` | off | Skip result image and segmentation instance dump |
| `--benchmark` | off | Segmentation benchmark |
| `--warmup` / `--runs` / `--rounds` | 20 / 200 / 3 | Per-stream warmup, timed frames and rounds |
| `--pipeline-streams` | 1 | One or two independent streams |
| `--opencv-threads` | 0 | 0 = all online CPUs |
| `--benchmark-json` / `--json-path` | none | Explicit benchmark JSON path |
| `--target` | `auto` | `x5`, `s100`, `s100p` or `s600`; `auto` resolves from board identity in the launcher |
| `--variant` | X5 `s-v2.0`, S `x-672` | Artifact variant; per-board default shown |
| `--asset-id` | omitted | Required with detection `--model-path`; segmentation uses manual artifacts |
| `--model-path` | resolved manifest path | Model file; segmentation accepts standalone path |
| `--test-img` | sample test data | BGR input image |
| `--label-file` | none | One class label per line for rendering |
| `--output` | `result.jpg` | Rendered output image |
| `--dump-dir` | none | Directory for the machine-comparable evidence dump |
| `--score-thres` | `0.25` | Confidence threshold, finite value in `[0,1]` |
| `--nms-thres` | `0.45` | NMS IoU threshold, finite value in `[0,1]` |
| `--priority` | `0` | Scheduling priority; applied on S, rejected on X5 |
| `--bpu-core` | `-1` | BPU core (`-1` = runtime default); applied on S, rejected on X5 |

<a id="interface-lifecycle"></a>
## Interface and lifecycle

The `yolov5::Yolov5` constructor in `inc/detect.hpp` checks the compiled target and scheduling parameters before loading the runtime. RAII releases acquired resources if initialization fails. The CLI loads the image and passes a caller-owned BGR buffer and source dimensions in `Input`.

| Method | Data and ownership |
| --- | --- |
| `preprocess` | Converts `Input` to an owned NV12 `Prepared` payload without SDK calls. |
| `infer` | Checks exact plane lengths and positive source dimensions before SDK allocation or copying. Uploads only the supplied payload. |
| `postprocess` | Decodes the supplied outputs. |
| `predict` | Runs the three stages and returns a `Prediction` containing `Result` and `RunEvidence` for this call. Later predictions leave it valid. |

`main` passes this value to the CLI for rendering and dumps. Each stage owns its data, so callers can keep several predictions.

**X5 detection**

- One packed NV12 model has a compact `[1,3,640,640]` input and three native F32 NHWC heads with `NONE` quantization and strides 8/16/32.
- Flat buffers require identical aligned and valid shapes. The backend rejects padding and checks capacity for the NV12 frame and `height*width*channels` floats per head. The dump records `alignedShape`, `stride` and `alignedByteSize`.

**S-series detection**

- One model contains split `Y[1,672,672,1]` and `UV[1,336,336,2]` inputs and three heads. The SDK reports `stride[]` and `alignedByteSize` in place of `alignedShape`.
- Before reading, the dequantizer checks native dtype, descriptor length and byte offsets. Element `(h,w,c)` starts at `(h*W + w)*stride[2] + c*stride[3]`.
- `stride[2]` must accommodate all channels of a pixel. S100 permits `stride[2]=1024` for 255 channels. Overlapping pixels are invalid. `stride[1]` must equal `width*stride[2]`. Overflow checks ensure the last addressed byte fits the allocation.
- The private dequantizer broadcasts scalar scale and zero-point values (length 1). The shared `c_utils` function `dequantizeTensorS32` indexes `scale_data[c]` and requires per-channel storage.
- Raw dumps include the full `alignedByteSize`, strides and complete scale and zero-point arrays for comparisons with padding.

- Ownership: both backends free only resources that were actually allocated, so
  a partially failed allocation never turns into a blind free. The X5 backend
  releases the task and buffers through an RAII lease; the S backend uses a
  guard that skips tensors whose `sysMem` was never assigned.
- The compiled build identity (`YOLOV5_TARGET_NAME`) must equal `--target`; build
  one binary per S alignment and run it on its matching target.

Python and C++ runtime behavior:

- **Default X5 variant.** The native launcher defaults to the `s-v2.0`
  artifact when neither `--variant` nor `--asset-id` is given; the Python
  runtime defaults to `n-v7.0`.
- **NMS.** X5 runs per-class `cv::dnn::NMSBoxes`: a score must be strictly
  greater than `--score-thres`, and each class keeps at most `top_k = 300`
  boxes. S runs `nms_bboxes`: a score equal to `--score-thres` is kept and
  there is no per-class cap.
- **Preprocessing.** Both native adapters use letterbox. Python defaults to letterbox for `x-672` and stretch for X5 and the converted 640×640 detectors.
- **Scheduling.** The S adapter applies the caller's `--priority` and
  `--bpu-core`. `--bpu-core` is a core *index* (`-1` = any, `0..3`) and
  is converted explicitly to the SDK's backend bitmask
  (`HB_UCP_BPU_CORE_0..3 = 1ULL<<0..3`, `HB_UCP_BPU_CORE_ANY = 1ULL<<7`);
  indices outside `-1..3` are rejected, and the raw index is never assigned to
  the backend field. X5 has no verified HB-DNN mapping for these flags, so
  non-default values are rejected.
- **Non-finite scores.** The decoder drops non-finite confidence values.

<a id="results-interpretation"></a>
## Results interpretation

- Exit code `0` means the run completed; `2` means a rejected or failed run. On
  failure with `--dump-dir`, a manifest with `return_code` and `error` is still
  written so the failure is traceable.
- For detector comparisons, keep `manifest.json` with the tensor files and use the [board evaluator](../../evaluator/README.md#command).

| Dump entry | Contents |
| --- | --- |
| Identity | `target`, `build_target`, `asset_id`, `model_path`, `image_path`, `binary_path` and file SHA-256 hashes. |
| Run | Effective parameters, UTC timestamp, `argv`, `cwd` and `return_code`. |
| Tensors | Shape, dtype, quantization kind, scale length, full scale and zero-point arrays, `quantizeAxis`, `alignedByteSize`, `stride[]` and `alignedShape` (null when unavailable). |
| `input/` | Submitted compact NV12 on X5 or valid Y/UV row bytes on S, excluding uninitialized padding. |
| `raw/` | Native F32 heads on X5 or the full S allocation, including pixel padding. Interpret the latter with the manifest strides. |
| `transformed/` | The same F32 heads on X5 or dequantized floats on S. |

Separate files for each tensor and stage keep raw and transformed data distinct. Each record gives the shape, byte count, filename and SHA-256.
