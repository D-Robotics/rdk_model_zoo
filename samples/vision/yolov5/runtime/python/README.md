English | [简体中文](README_cn.md)

# YOLOv5 Python runtime

<a id="overview"></a>
## Python inference

Run YOLOv5 object detection with the X5 or S model protocol. `YOLOv5Task` loads the selected runtime and provides the complete preprocessing, inference and postprocessing chain.

Converted profiles `s-v2.0-native-20261102` and `n-v7.0-native-20261102` have independent filenames and exact manifest identities. Defaults remain X5 `n-v7.0` and S `x-672`. New models use 640×640 nearest-neighbor stretch and three NHWC float32 raw heads; new S F32 outputs bypass legacy dequantization. New S profiles bind the Python runtime; the historical C++ S32/672 adapter is incompatible. Board performance, accuracy and execution remain pending.

YOLOv5 v7.0 instance segmentation uses the standalone `YOLOv5Segmentation` class on X5, S100, S100P and S600. Download the n/s/m/l/x variants using [the model guide](../../model/README.md#segment-preparation).

<a id="directory"></a>
## Directory structure

```text
python/
├── cli.py  # Published selection, arguments, listing/dry-run and rendering
├── detection.py  # Tensor contract, runner, decode math and model stages
├── segmentation.py  # v7.0 anchor and prototype mask pipeline
├── main.py  # Command-line entry: construct the model and call predict
└── run.sh  # Locate the Python entry and forward arguments
```

<a id="environment"></a>
## Environment

Use Python 3 with NumPy and OpenCV. Board inference additionally needs the matching `hbm_runtime`; S post-processing uses the declared quantization descriptors and may need the host CPU packages listed by the sample. `--help`, `--list-models`, and explicit-target `--dry-run` do not load the SDK, download models, or read board identity. X5 binds one packed uint8 NV12 tensor `(640*640*3/2,)`; S binds Y `(1,672,672,1)` and UV `(1,336,336,2)`.

<a id="usage"></a>
## Usage

From the repository root, after the explicit model preparation in `model/README.md`:

```bash
python3 -m samples.vision.yolov5.runtime.python.main --target x5 --variant n-v7.0
```

This writes `samples/vision/yolov5/test_data/result_unified.jpg` and prints JSON detection arrays; exit code `0` is success. A custom S invocation is:

```bash
python3 -m samples.vision.yolov5.runtime.python.main \
  --target s100 --variant x-672 \
  --asset-id s:yolov5:s100/yolov5x_672x672_nv12.hbm \
  --model-path samples/vision/yolov5/model/s100/yolov5x_672x672_nv12.hbm \
  --test-img samples/vision/yolov5/test_data/kite.jpg
```

`bash samples/vision/yolov5/runtime/python/run.sh --target x5 --variant n-v7.0` is the same module entry. The S command is conditional on a prepared model and recognized S100 board. Both examples run as written on a prepared board.

<a id="segmentation-usage"></a>
## Instance segmentation

Prepare the matching artifact under `model/<target>/yolov5n-seg.bin` for X5 or `model/<target>/yolov5n-seg.hbm` for S-series as documented in [Model preparation](../../model/README.md). For the other sizes, replace n with s, m, l or x. From the repository root:

```bash
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target x5 --variant n-v7.0 --dry-run
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target x5 --variant n-v7.0
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target s100 --variant n-v7.0 --model-path samples/vision/yolov5/model/s100/yolov5n-seg.hbm
```

Use `--list-models --task segment` to show the published paths and URLs for all variants and boards. For custom segmentation artifacts, provide `--model-path` without an asset ID. All targets use centered letterbox to 640×640 with pad value 114. X5 uses packed NV12; S uses split Y `(1,640,640,1)` and UV `(1,320,320,2)`. The three packed heads are NHWC `(1,80,80,351)`, `(1,40,40,351)`, and `(1,20,20,351)`; the prototype is `(1,160,160,32)`. X5 may add singleton axes to output metadata. Supported integer outputs require valid SCALE metadata and are converted to F32 before decode. Explicit `--model-path` overrides are reported as `manual` by `--dry-run`.

<a id="parameters"></a>
## Parameters

| option | type | default | meaning |
|---|---|---|---|
| `--task` | choice | `detect` | `detect`, `segment` (alias `seg`) |
| `--max-det` | int | `null` | segmentation only; effective default 100, positive maximum instances |
| `--no-save` | flag | `false` | skip annotated output file |
| `--target` | choice | `auto` | `auto`, `x5`, `s100`, `s100p`, or `s600`; execution still requires a supported asset |
| `--variant` | string | `null` | detection: effective `n-v7.0` for X5 and `x-672` for S; segmentation: `n-v7.0`, `s-v7.0`, `m-v7.0`, `l-v7.0`, `x-v7.0` (default `n-v7.0`) |
| `--asset-id` | string | `null` | exact manifest reference for a custom path |
| `--model-path` | path | `null` | existing model; detection requires matching asset ID while segmentation accepts a manually prepared path |
| `--test-img` | path | `null` | effective X5 `test_data/bus.jpg`, S `test_data/kite.jpg` |
| `--label-file` | path | `samples/vision/yolov5/test_data/coco_classes.names` | visualization labels |
| `--img-save-path` | path | `samples/vision/yolov5/test_data/result_unified.jpg` | annotated output image |
| `--score-thres` | float | `0.25` | confidence threshold in [0,1] |
| `--nms-thres` | float | `0.45` | IoU threshold in [0,1] |
| `--resize-type` | int choice | `null` | detection: effective X5 `0` stretch or S `1` letterbox; segmentation: only `1` letterbox |
| `--classes-num` | int choice | `80` | published contract is exactly 80 |
| `--anchors` | comma float list | `[10, 13, 16, 30, 33, 23, 30, 61, 62, 45, 59, 119, 116, 90, 156, 198, 373, 326]` | 9 anchor pairs |
| `--strides` | comma int list | `[8, 16, 32]` | three output strides |
| `--priority` | int | `0` | scheduler priority 0..255 |
| `--bpu-cores` | int list | `[0]` | nonnegative BPU indexes |
| `--list-models` | flag | `false` | print detection manifest references or segmentation paths without SDK |
| `--dry-run` | flag | `false` | explicit target only; print selection/protocol without SDK |

`--list-models` and `--dry-run` are mutually exclusive. Invalid user/runtime conditions return `2`.

<a id="results"></a>
## Results

The CLI prints `boxes`, `scores`, and `class_ids`, then saves the image path given by `--img-save-path`. `YOLOv5Task.infer` (alias `forward`) returns native output arrays without dequantization or reshaping; `postprocess` (alias `post_process`) applies S metadata dequantization when required, sigmoid/anchor decoding, thresholding, NMS, and inverse geometry. X5 passes XYXY boxes to OpenCV `NMSBoxes`, which interprets them as XYWH. S uses class-wise XYXY NMS, so results can differ between targets.

Segmentation prints the same detection arrays alongside `mask_shapes` and `mask_pixels` for each instance, then saves the image with the masks blended over the source. For example, one synthetic instance could produce:

```json
{"boxes": [[92.0, 69.0, 108.0, 99.0]], "scores": [0.25], "class_ids": [7], "mask_shapes": [[30, 16]], "mask_pixels": [480]}
```

<a id="integration-example"></a>
## Integration example

After a matching model is prepared and the board target is recognized, this complete example defines all variables and compares explicit stages with `predict`:

```python
from pathlib import Path
import cv2
import numpy as np
from samples.vision.yolov5.runtime.python.cli import resolve_selection
from samples.vision.yolov5.runtime.python.detection import YOLOv5Task

target = "x5"
variant = "n-v7.0"
asset_id = "x5:yolov5:yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin"
model_path = Path("samples/vision/yolov5/model/yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin")
image_path = Path("samples/vision/yolov5/test_data/bus.jpg")
image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
if image is None:
    raise FileNotFoundError(image_path)
selection = resolve_selection(target, variant=variant, asset_id=asset_id, model_path=model_path)
task = YOLOv5Task(selection, score_thres=0.25, nms_thres=0.45)
task.set_scheduling_params(priority=0, bpu_cores=[0])
prepared = task.preprocess(image)
native_outputs = task.infer(prepared.tensors)
explicit_result = task.postprocess(native_outputs, prepared.context)
composed_result = task.predict(image)
for key in ("boxes", "scores", "class_ids"):
    assert np.array_equal(getattr(explicit_result, key), getattr(composed_result, key))
print(explicit_result.boxes, explicit_result.scores, explicit_result.class_ids)
```

For a manually prepared segmentation artifact:

```python
from samples.vision.yolov5.runtime.python.segmentation import YOLOv5Segmentation
task = YOLOv5Segmentation("samples/vision/yolov5/model/x5/yolov5n-seg.bin", target="x5")
prepared = task.preprocess(image)
native_outputs = task.infer(prepared.tensors)
result = task.postprocess(native_outputs, prepared.context)
assert np.array_equal(result.boxes, task.predict(image).boxes)
print(result.boxes, result.scores, result.class_ids, [mask.shape for mask in result.masks])
```

<a id="stage-io"></a>
## Stage I/O

- `preprocess(image, resize_type=None)` (alias `pre_process`) accepts HWC uint8 BGR and returns `PreparedInput(tensors, context)`. It converts to target NV12 and stores original H/W and resize mode in immutable context.
- `infer(tensors)` (alias `forward`) validates names, shape, dtype, and finiteness, then returns native output arrays. It does not decode, dequantize, reshape, or mutate them.
- `postprocess(outputs, context, score_thres=None, nms_thres=None)` (alias `post_process`) consumes the matching context and returns owned `DetectionResult(boxes, scores, class_ids)`.
- `predict` composes the same stages. Context is per call; zero threshold overrides are preserved.

Segmentation stages use the same explicit sequence: `preprocess` returns the named physical NV12 tensors and immutable per-image geometry; `infer` validates and returns owned native arrays; `postprocess` applies validated SCALE to integer outputs, decodes boxes, runs class-wise NMS and returns owned `SegmentationResult(boxes, scores, class_ids, masks)`. Each mask is a uint8 array of 0/1 in the integer-truncated original box ROI, with matching height and width. `predict` composes all three stages; empty results retain array shapes and include an empty mask list.

<a id="troubleshooting"></a>
## Troubleshooting

- A custom detection path without its exact manifest `--asset-id` is rejected.
- For historical detection, X5 `--variant` must be one of the nine published tags; S accepts only `x-672` on S100/S600.
- Wrong native output shape/dtype/quantization metadata is rejected before inference; no name-based layout guessing is used.
- X5 and S use different input containers and resize defaults. Do not feed packed X5 tensors to S or split S tensors to X5.
