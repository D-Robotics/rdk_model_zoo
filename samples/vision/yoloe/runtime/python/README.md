English | [简体中文](README_cn.md)

# YOLOE Python runtime

<a id="overview"></a>
## Python inference

Run YOLOE-v8/11/26 prompt-free detection and instance segmentation. `YOLOE` initializes the selected runtime and returns boxes, scores, class IDs and masks through `predict`.

<a id="directory"></a>
## Directory structure

```text
python/
├── backend.py  # NV12 binding, native head validation and SDK runner
├── cli.py  # Arguments, previews and result rendering
├── geometry.py  # DFL image resizing and inverse box mapping
├── spec.py  # Model selection and configuration validation
├── main.py  # Command-line entry: construct the model and call predict
├── run.sh  # Locate the Python entry and forward arguments
└── yoloe.py  # Model stages, head selection and mask decoding
```

<a id="environment"></a>
## Environment

Use Python 3.10+ with NumPy, OpenCV, SciPy and PyYAML. For inference, use `hbm_runtime` from the [matching board image](../../README.md#prerequisites).

```bash
python3 -m pip install numpy opencv-python scipy pyyaml
```

For the [X5 build with ten FLOAT32 heads](../../model/README.md#converted-x5-11s-2026-11-02), select `--target x5 --variant 11s-native-20261102`. It uses full-range NV12, as do local X5 v8s/m/l and E26 models. Original 11s/m/l models use the I420 conversion.

<a id="usage"></a>
## Usage

```bash
# cwd: repository root
bash samples/vision/yoloe/model/download.sh --target x5 --variant 11s
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11s
```

Once the default model is present, `bash samples/vision/yoloe/runtime/python/run.sh` detects the board and selects its default. For a custom X5 run, prepare 11m first.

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
| `--img-save-path` | str | `samples/vision/yoloe/outputs/result.jpg` | Output image with boxes and masks |
| `--score-thres` | float | `0.25` | Sigmoid confidence threshold (E11/v8 ≥, E26 >) |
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

X5 11/v8 clamps confidence to `[1e-6,1-1e-6]` before logit conversion; S11/26 use the supplied threshold directly.

<a id="results"></a>
## Results

`predict` returns an owned `Result`. For no detections, boxes have shape `[0,4]` and scores and IDs have shape `[0]`.

| Field | Shape and meaning |
| --- | --- |
| `Result.boxes` | float32 `[N,4]` xyxy source pixels clipped to `[0,W]` and `[0,H]` |
| `scores` | float32 `[N]` sigmoid probabilities |
| `class_ids` | int64 `[N]` indices into the PF vocabulary, requiring mapping for COCO |
| `masks` (X5 DFL) | `mask_layout="full"`, bool `[N,H,W]` |
| `masks` (S11 and E26) | `mask_layout="roi"`, one binary `uint8 {0, 1}` ROI per integer-truncated box, possibly zero width or height |

The CLI writes one overlay to `samples/vision/yoloe/outputs/result.jpg`. Use `--no-save` to skip it. Access boxes and individual masks via the Python API.

The JSON summary includes `target`, `variant`, `count`, `class_ids`, `scores`, `mask_layout` and `image_saved` (overlay path or `null`).

<a id="integration-example"></a>
## Integration Example

Prerequisites: a Python 3.10+ environment and the 11s model explicitly prepared on X5 with `model/download.sh`; on-board runs load the board `hbm_runtime` SDK.

```python
# cwd: repository root; on X5 after the explicit model/download.sh step
from samples.vision.yoloe.runtime.python.spec import resolve_selection, SAMPLE_DIR
from samples.vision.yoloe.runtime.python.cli import load_inputs
from samples.vision.yoloe.runtime.python.yoloe import YOLOE, Config
selection = resolve_selection("x5", variant="11s")
image, labels = load_inputs(SAMPLE_DIR / "test_data/office_desk.jpg", SAMPLE_DIR / "test_data/classes.names")
task = YOLOE(selection, Config())
result = task.predict(image)
print(result.boxes.shape, result.mask_layout)
```

Configuration and validation live in `spec.py`, shared with the native launcher without importing image or SDK modules. `from samples.vision.yoloe.runtime.python.yoloe import Config` is also supported.

<a id="stage-io"></a>
## Three-Stage I/O

`YOLOE(selection, Config(), runner=...)` uses a frozen configuration. Call `task.close()` after the final frame, or use `with YOLOE(selection, Config()) as task:` to release the runner automatically. The model also owns a runner supplied by the caller.

1. `preprocess` accepts nonempty uint8 BGR HWC and returns `Prepared.tensors` plus per-image `context`. E11/v8 truncates letterbox dimensions and pads with 127, or stretches with nearest-neighbor. E26 rounds dimensions and pads with 114.
2. `infer` calls the runner once. Consume borrowed `RawOutputs` before the next call or copy them.
3. `postprocess` needs the same context to undo the actual horizontal and vertical resize scales. It dequantizes integer heads using scalar or declared-axis SCALE metadata and passes float32 through. Class values remain logits until sigmoid.

| Input or output | Layout |
| --- | --- |
| X5 | 614400 packed uint8 NV12 bytes, one-dimensional |
| S series | uint8 Y `[1,640,640,1]`, UV `[1,320,320,2]` |
| Strides 8/16/32 | NHWC cls 4585, box 64 (E11/v8) or 4 (E26), mces 32 |
| Shared prototype | NHWC `[1,160,160,32]` |
| S11 catalog | float32 cls, int32 boxes and coefficients, int16 prototype |
| S26 catalog | int32 cls, boxes and coefficients, int8 prototype |

Full shapes determine the ten roles regardless of output order or names. E11/v8 decodes four 16-bin DFL distributions per anchor and runs classwise NMS. E26 decodes direct LTRB distances (`reg_max=1`) and keeps global Top-K without NMS.

- **X5 DFL** — Crop sigmoid probabilities at floating box bounds on the 160×160 grid. Resize bilinearly to 640×640, remove padding, resize bilinearly to source size and keep values `> 0.5`.
- **S11** — Clip to letterbox content, interpolate the binary crop with Lanczos4 and optionally apply opening. Set nonzero pixels to 1.
- **E26** — Interpolate logits to 640×640 before thresholding at zero. Remove padding and restore binary masks with nearest-neighbor interpolation.

To inspect intermediates, replace the `predict` call above with these steps.

```python
prepared = task.preprocess(image)
raw = task.infer(prepared)
result = task.postprocess(raw, prepared.context)
task.close()
```

The library `Config` defaults `do_morph=False`; the CLI passes `do_morph=True` for S11 runs (use `--no-morph` to disable). `YOLOE.set_scheduling_params` forwards scheduling options to `runner.set_scheduling_params`.

X5 DFL accepts RGB-shaped metadata layouts `[1,3,640,640]` and `[1,640,640,3]`; either still transports 614400 packed NV12 bytes. The NHWC RGB descriptor applies to DFL models only.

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

### Private conversions

For v8s/m/l, 11s/m/l and 26n/s/m/l/x on all four boards, use a local model with ten FLOAT32 NHWC outputs.

- Python and the launcher take `--target`, `--variant`, `--model-path` and `--local-float-sha256`.
- The native C++ binary takes `--local-float` and `--model-sha256`. Board, digest and tensor checks apply even without a catalog ID.

### Local X5 INT16 classification heads

For mixed precision on YOLOE-11/v8 s, m and l, see the [conversion recipe](../../conversion/README.md#x5-int16). Pass the SHA-256 of `*_cls_int16.bin` with the base variant.

The runtime expects three symmetric scalar SCALE INT16 class heads, seven FP32 heads and full-range NV12 input. It reads the physical strides and restores floating logits on the CPU.

### Mixed-precision X5 downloads

Run from the repository root. Choose `11s-int16`, `11m-int16`, `11l-int16`, `v8s-int16`, `v8m-int16` or `v8l-int16` for three INT16 classification heads and seven FP32 outputs.

```bash
python3 samples/vision/yoloe/model/download.py --target x5 --variant 11m-int16
python3 samples/vision/yoloe/runtime/python/main.py --target x5 --variant 11m-int16
```
