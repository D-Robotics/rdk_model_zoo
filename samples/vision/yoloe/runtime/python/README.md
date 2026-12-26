English | [简体中文](README_cn.md)

# YOLOE Python runtime

Pass `--no-save` for normal inference without result files. Local X5 v8s/m/l and E26 use full-range NV12. Legacy 11s/m/l retain I420 conversion. S boards retain split Y and UV inputs.

The converted X5 artifact is selected explicitly with `--target x5 --variant 11s-native-20261102`; it retains all ten FLOAT32 heads and uses the artifact-specific full-range NV12 input conversion. See the [exact artifact identity](../../model/README.md#converted-x5-11s-2026-11-02). Legacy defaults and measurements remain unchanged; this artifact has no board accuracy or performance measurement.

<a id="overview"></a>
## Python inference

Run YOLOE-11/26 prompt-free detection and instance segmentation. `YOLOE` initializes the selected runtime and returns boxes, scores, class IDs and masks through `predict`.

<a id="directory"></a>
## Directory structure

```text
python/
├── cli.py  # Published selection, configuration, arguments and result rendering
├── main.py  # Command-line entry: construct the model and call predict
├── run.sh  # Locate the Python entry and forward arguments
└── yoloe.py  # Model stages, tensor binding, runner and prediction
```

<a id="environment"></a>
## Environment

Python 3.10+, NumPy/OpenCV/SciPy/PyYAML. Only actual model execution imports board `hbm_runtime`. See [root prerequisites](../../README.md#prerequisites) for recorded dependency versions and boundaries. Published S100 YOLOE-11s and S100/S100P YOLOE-26 n/s/m/l/x models run with their native SCALE-quantized outputs.

<a id="usage"></a>
## Usage

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s
```

Zero-argument execution detects the local board and derives the default variant. Download the selected published model before inference. Customized X5 example:

```bash
# cwd: repository root; first prepare 11m using model/download.sh --target x5 --variant 11m
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m --score-thres 0.35 --resize-type 0
```

Success is rc=0 with JSON detection count/classes/scores/result path; errors return rc=2. Dry-run previews the selection and configuration; SDK compatibility is exercised by real inference.

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | str | `auto` | Execution target; auto reads local identity |
| `--variant` | str | `null` | v8s/m/l, 11s/m/l or 26n/s/m/l/x; target-specific default |
| `--asset-id` | str | `null` | Exact source publication ID |
| `--model-path` | str | `null` | Original publication or separately converted float file |
| `--local-float-sha256` | str | `null` | Local float conversion digest; requires model path |
| `--test-img` | str | `samples/vision/yoloe/test_data/office_desk.jpg` | Input image decoded as BGR |
| `--label-file` | str | `samples/vision/yoloe/test_data/classes.names` | Hash-pinned ordered 4585-class vocabulary |
| `--no-save` | flag | `false` | Saving is enabled by default. This flag disables it. |
| `--img-save-path` | str | `samples/vision/yoloe/test_data/result.jpg` | Output image with boxes and masks |
| `--score-thres` | float | `0.25` | Strict sigmoid confidence threshold |
| `--nms-thres` | float | `null` | 11 default 0.7; forbidden for 26 |
| `--resize-type` | int | `1` | 11: 0 stretch/1 letterbox; 26 requires 1 |
| `--no-morph` | flag | `false` | Disable S11 CLI default mask opening |
| `--no-contour` | flag | `false` | Disable mask contour outlines |
| `--max-det` | int | `300` | 26 Top-K count 1..8400; 11/v8 keep at most 300 after NMS |
| `--multi-label` | flag | `false` | 26 only: multiple classes per anchor |
| `--priority` | int | `0` | Scheduling priority 0..255 |
| `--bpu-cores` | int | `[0]` | Nonnegative core IDs; board-specific validity is checked by SDK |
| `--list-models` | flag | `false` | List publication matrix without SDK |
| `--dry-run` | flag | `false` | Resolve selection without loading; explicit target required |

X5 11 clamps confidence to `[1e-6,1-1e-6]` before logit conversion; S11/26 use the supplied threshold directly.

<a id="results"></a>
## Results

`Result.boxes` is float32 `[N,4]` continuous original-image xyxy pixels, clipped to `[0,W]/[0,H]`; `scores` is float32 `[N]` sigmoid probability and `class_ids` is int64 `[N]` fixed-vocabulary ID, not COCO category ID. X5 DFL crops probabilities and returns full-image bool masks `[N,H,W]` (`mask_layout="full"`). S11 and E26 return one ROI per detection (`mask_layout="roi"`). S11 truncates box coordinates to integers, allows zero width or height for degenerate ROIs and returns strictly binary `uint8 {0, 1}`. E26 returns bool masks. Results own their memory.

The CLI saves a colored overlay (default `test_data/result.jpg`) and prints a JSON report with the keys `target`, `variant`, `count`, `class_ids`, `scores`, `mask_layout` and `image_saved` (the path of the saved overlay image). `Result.boxes` is part of the Python `predict` API; the CLI JSON does not include boxes, and no separate mask image file is written. The CLI entry is organized as: `main.py` resolves the selection, builds the `Config`, constructs `YOLOE` (the model loads its own runner), calls `predict` once and renders the result; `cli.py` owns the options, published-asset selection/listing, the `--list-models`/`--dry-run` modes, input loading and the JSON report/overlay rendering. All model stages — binding, runner, decode — live in `yoloe.py`.

<a id="integration-example"></a>
## Integration Example

Prerequisites: a Python 3.10+ environment and the 11s model explicitly prepared on X5 with `model/download.sh`; on-board runs load the board `hbm_runtime` SDK.

```python
# cwd: repository root; on X5 after the explicit model/download.sh step
from samples.vision.yoloe.runtime.python.cli import resolve_selection, SAMPLE_DIR
from samples.vision.yoloe.runtime.python.cli import load_inputs
from samples.vision.yoloe.runtime.python.yoloe import YOLOE, Config
selection = resolve_selection("x5", variant="11s")
image, labels = load_inputs(SAMPLE_DIR / "test_data/office_desk.jpg", SAMPLE_DIR / "test_data/classes.names")
task = YOLOE(selection, Config())
result = task.predict(image)
print(result.boxes.shape, result.mask_layout)
```

Configuration and validation live in `cli.py`, shared with the native launcher without importing image or SDK modules. `from...yoloe import Config` is also supported.

<a id="stage-io"></a>
## Three-Stage I/O

`YOLOE(selection, Config, runner=...)` constructs the task; Config is frozen. The stages are spelled `preprocess` / `infer` / `postprocess`, with the established `pre_process` / `forward` / `post_process` names as thin aliases (one implementation per stage). preprocess accepts nonempty uint8 BGR HWC and returns `Prepared.tensors` plus this image’s `context`. X5 sends 614400 packed NV12 bytes as a 1D array. S sends Y `[1,640,640,1]` and UV `[1,320,320,2]`. Version 11 truncates resize dimensions and pads 127 (stretch uses nearest); 26 rounds dimensions and pads 114.

infer calls the runner once, preserving native output dtype. postprocess applies validated SCALE dequantization to integer heads; float32 heads pass through. Classification remains raw logits until the decoder applies sigmoid. `RawOutputs` borrows SDK arrays: consume before the next call, or copy explicitly. Each stride 8/16/32 provides cls 4585, box 64 (11) or 4 (26), and mces 32 channels, plus NHWC `[1,160,160,32]` proto. Complete shapes uniquely bind actual outputs; names/enumeration order are not assumptions.

S26 uses split NV12 Y `[1,640,640,1]` and UV `[1,320,320,2]`, with int32 classification/box/mask coefficients and int8 prototypes. S11 uses float32 classification, int32 DFL boxes/mask coefficients and int16 prototypes. Per-channel SCALE descriptors use their declared axis; scalar SCALE descriptors apply to the whole tensor.

postprocess requires matching context. E11/v8 use DFL and NMS: X5 crops low-resolution mask probabilities before two linear resizes; S11 normalizes nonzero pixels to 1 after Lanczos4 and optional opening, preserving zero-sized ROI axes. Version 26 interpolates logits at 640 before binarization, unpadding and nearest restoration, and returns bool ROI masks. Boxes use actual per-axis integer resize scales. Each `predict` call carries its own image context end to end; call it once per image.

When intermediate tensors are needed, call the three stages explicitly; this is equivalent to `predict` and still runs inference exactly once:

```python
prepared = task.preprocess(image)
raw = task.infer(prepared)
result = task.postprocess(raw, prepared.context)
```

The library `Config` defaults `do_morph=False`; the CLI passes `do_morph=True` for S11 runs (use `--no-morph` to disable). Scheduling is exposed through `runner.set_scheduling_params`.

X5 accepts RGB-shaped metadata layouts `[1,3,640,640]` and `[1,640,640,3]`; either still transports 614400 packed NV12 bytes. The shared binder enables NHWC RGB metadata only for the explicit YOLOE-11 contract. It does not relax the other samples’ input contracts.

<a id="troubleshooting"></a>
## Troubleshooting

| Symptom | Cause and action |
| --- | --- |
| `Invalid tensor quantization scales/zero-points` | Integer outputs require finite positive SCALE metadata with matching channel axis and zero-points. |
| `Local float SHA-256 mismatch` | Local bytes differ from the supplied digest; verify the conversion output, never reuse the original publication hash. |
| `No unique YOLOE asset` | Conflicting target/variant/asset-id or absent asset; inspect --list-models, never rename a file to impersonate a target. |
| `Vocabulary checksum mismatch` | Restore matching ordered labels; relabeling does not change learned classes. |
| `Unsupported YOLOE dtype` | Use float32 outputs, or the selected S model’s native integer heads and SCALE descriptors. |

To prepare a separate float32-output model, follow the [conversion preparation guide](../../conversion/README.md) for ONNX checks, target-specific calibration and compilation.

<!-- BEGIN CPU S CONVERSIONS 20261104 -->

## Additional CPU PTQ S profiles (2026-11-04)

These exact trained-checkpoint exports passed the source host gate and the full-output CPU source/CPU SDK gate (three frozen images plus deterministic random input, atol=1e-4, rtol=1e-3). Each target has its own INT16 PTQ, compiler metadata, OE report and checksum in `converted_targets_20261103.json`. Compiler estimates describe conversion; board accuracy, Runtime 1/2 concurrency and C++ 1/2 streams remain not run.

Models and intermediate outputs stay on dev-server. The Mac holds code and metadata only; Archive uploads stream from server files without a local model copy.

| Target | Native variant | Manifest filename | SHA-256 | Bytes |
|---|---|---|---|---:|
| s100 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-e/yoloe_26n_seg_pf_nashe_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `6582c867d89472f3b5c6aed29944fb15768fcc07adb376965dd831c617a0ed30` | 167799968 |
| s100p | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-m/yoloe_26n_seg_pf_nashm_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `9358de5bc440818e81cd51fbdf669e68b65dbc32060b95fabc7304e5238ad0f2` | 174226456 |
| s600 | `26n-native-cal32-cpuptq-20261103-o1` | `s:yoloe26_seg:nash-p/yoloe_26n_seg_pf_nashp_640x640_nv12_float_cal32_20261103_o1_cpuptq.hbm` | `bd831c5607a7091c19d63ba4e8ffa0db41d9b818f3a65139550fb19010253efd` | 12553336 |
| s600 | `11s-int16-cal32-cpuptq-s-o1-20261103` | `s:yoloe11_seg:nash-p/yoloe_11s_seg_pf_nashp_640x640_nv12_float_20261103_o1_cpuptq.hbm` | `d0f400a5e1f7d9fe59cbde4b0b0b9841c16b19588d67b660bd7305dfeb5520e5` | 54169136 |

<!-- END CPU S CONVERSIONS 20261104 -->

### Private conversions

Use the Python entry point with `--target`, `--variant`, `--model-path` and `--local-float-sha256` for v8s/m/l, 11s/m/l or 26n/s/m/l/x PF verification on the four boards. Ten float heads are required. Direct C++ invocations use `--local-float` with `--model-sha256`. Unlisted combinations have no publication ID. Execution still checks board identity, file digest and tensors.

### Local X5 INT16 classification heads

For local YOLOE-11/v8 PF s, m and l conversions, add
`--target x5 --local-graph --x5-int16-cls --compile` to the preparation command
and supply a disjoint validation set via `--validation-images`. Use 32 calibration images for 11l, v8s, v8m and v8l and 64 for 11s and 11m
to match the tested sample counts. With O1 and two compiler jobs, the recipe
uses automatic calibration for 11l, v8s and v8l and max calibration
(percentile 0.99999) for the other variants.
After compilation, `hb_model_modifier` removes only the dequantizers for
`cls_8`, `cls_16` and `cls_32`. Use the resulting `*_cls_int16.bin` and its own
SHA-256 digest.

Pass the digest via `--local-float-sha256` in Python or
`--local-float --model-sha256` in C++. This mixed path requires three symmetric
scalar SCALE INT16 classification heads and seven FP32 heads. It uses full-range
NV12 and restores floating logits on the CPU, respecting the physical tensor
strides. Verify the board metadata, dual-stream memory and full validation accuracy
separately. This option does not register a release artifact.

### Mixed-precision X5 downloads

Run from the repository root. Select `11s-int16`, `11m-int16`, `11l-int16`,
`v8s-int16`, `v8m-int16` or `v8l-int16`. Defaults are unchanged. Three classification
outputs use INT16 and seven other outputs use FP32. The 11l dual-stream test left
only 40 KiB in the 320 MiB dedicated heap. Check available memory before adding cameras.

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```
