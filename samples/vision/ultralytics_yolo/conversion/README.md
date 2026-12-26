English | [简体中文](README_cn.md)

# Ultralytics YOLO conversion


This directory turns a float Ultralytics checkpoint into the ONNX graph and
then into the target BPU artifact used by the shared Python sample. Export and
compilation run on a host; they are not board runtime operations. Export covers
YOLOv8/YOLO11 DFL detection and YOLO26 direct-LTRB detection; classification,
segmentation, pose and OBB export entries are also listed below.
This directory also documents Ultralytics official `format="rdk"` and
Ultralytics Platform cloud export (RDK X5 only). The Python runtime accepts
the export directory, its `metadata.yaml` or a sibling `.bin`. See
[export compatibility](#ultralytics-rdk-export).

<a id="source-model"></a>

## Source model

Input is a local Ultralytics PyTorch `.pt` checkpoint matching the selected task. `/models/*.pt` paths below are prepared by the operator; custom weights are not bundled. The [published model inventory](../model/README.md) lists compiled `.bin`/`.hbm` runtime artifacts separately from conversion checkpoints.

<a id="directory"></a>
## Directory structure

```text
conversion/
├── compile_v9_seg.py
├── export_v9_seg.py
├── segmentation_ptq.py
├── tests/
├── licenses/
├── UPSTREAM_NOTICE.md
├── imgs/  # Files for imgs
├── yolo26/  # Files for yolo26
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── config_x5.yaml  # Configuration
├── export_monkey_patch.py  # Python script
├── mapper.py  # Python script
├── mapper_s.py  # Python script
├── mapper_x5.py  # Python script
├── prepare_x5_onnx.py  # X5 ONNX pre-processing helper
├── requirements.txt  # Source or data file
├── verify_ltrb.py  # Direct LTRB verification
└── workflow.py  # Python script
```

Exporters can call `verify_ltrb.verify(raw, reference, strides, classes=80)`. Pass pairs of NHWC class logits and box distances in ascending stride order. The reference is a `[1, 4+C, N]` tensor of pixel xywh coordinates and probabilities. Use `strict=True` to check every location. The default checks boxes where either probability reaches 0.001 and limits background drift to 0.5 pixels.

For X5 recipes requiring headerless float32 NCHW inputs, run this command from the repository root with 100 matching `.npy` files and a new destination. Keep the manifest with both source and output SHA-256 digests.

```bash
python3 utils/py_utils/x5_calibration.py "$CALIB_NPY_DIR" "$CALIB_RAW_DIR" --shape 1 3 640 640 --count 100 > calibration.json
```

<a id="toolchain-targets"></a>
## Prepare the two host environments

Use an Ultralytics training/export environment for the first step. It must
already contain the `ultralytics` package, PyTorch, and the ONNX export
dependencies appropriate for the checkpoint. Pass a local checkpoint path and
verify it before invoking the script. The script calls `ultralytics.YOLO`
directly; a known bare model name may resolve to an online checkpoint. Pass an
existing absolute `.pt` path to select the local checkpoint used for export.

Use the matching D-Robotics OpenExplorer environment for the second step.
For the training/export environment, Ubuntu 22.04 with Python 3.10 is
recommended (a CUDA-capable GPU for training; verify with
`torch.cuda.is_available()`). Source `.pt` weights should be trained with the
`ultralytics/ultralytics` repository, or use officially released Ultralytics
pretrained weights; no program changes are required during training, and the
model `forward` method must not be modified. Per-target compiler entry:

| Target | Compiler check | Artifact | Calibration file | Input convention in the compiler config |
| --- | --- | --- | --- | --- |
| X5 | `hb_mapper --version` | `.bin` | raw float32 `.rgbchw` | `bayes-e`, runtime `nv12` |
| S100 | `hb_compile --help` | `.hbm` | float32 `.npy`, values divided by 255 | `nash-e`, runtime `nv12` |
| S100P | `hb_compile --help` | `.hbm` | float32 `.npy`, values divided by 255 | `nash-m`, runtime `nv12` |
| S600 | `hb_compile --help` | `.hbm` | float32 `.npy`, values divided by 255 | `nash-p`, runtime `nv12` |

The mapper checks that the compiler is sourced, the ONNX model has exactly one
static `tensor(float)` rank-4 input, and the calibration directory contains
JPG, JPEG, or PNG files. Install missing dependencies before running the mapper.
The compiler environment and the board runtime image are separate; do not
copy `hb_mapper` or `hb_compile` installation steps into a board setup.

For X5, the mapper is also installable as a pip package (hb_mapper is
expected to be 1.24.3 or newer):

```bash
conda create -n rdk_env python=3.10 -y
conda activate rdk_env
pip install rdkx5-yolo-mapper
hb_mapper --version
# If PyPI is slow, use a mirror:
pip install rdkx5-yolo-mapper -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com
```

If a download is interrupted and leaves an incomplete package, retry the
install.

For X5, the OE 1.2.8 CPU image can be
loaded and started on an x86 Linux host as follows. Use the D-Robotics image
and tag supplied with your release if they differ from this example; the
source download is the [X5 toolchain package](https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz).

```bash
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
docker load -i docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
docker images
docker run -it --rm --network host --shm-size=15g \
  -v "$(pwd)":/workspace --workdir /workspace \
  openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 /bin/bash
```

The CPU image covers model conversion; the GPU image from the same OE 1.2.8
release is optional for extended environments with GPU dependencies:

```bash
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/docker_openexplorer_ubuntu_20_x5_gpu_v1.2.8.tar.gz
docker load -i docker_openexplorer_ubuntu_20_x5_gpu_v1.2.8.tar.gz
```

Offline
images are also available from the D-Robotics developer community:
<https://forum.d-robotics.cc/t/topic/35229>. Verify a fresh Docker install
with `docker --version` and `docker run hello-world` (install:
[Docker documentation](https://docs.docker.com/engine/install/)).

For S, select the image matching S100/S100P or S600 from the [RDK S OE
toolchain documentation](https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview)
or the [toolchain download page](https://toolchain.d-robotics.cc/), then load
and mount it in the same way:

```bash
docker load -i ai_toolchain_ubuntu_22_s100_<release>.tar
docker images
docker run -it --rm --network host --shm-size=15g \
  -v "$(pwd)":/workspace --workdir /workspace \
  <loaded-s100-or-s600-image>:<tag> /bin/bash
```

The S release pages distinguish [S100/S100P](https://developer.d-robotics.cc/rdk_s_doc/Advanced_development/toolchain_development/algorithm_toolchain/overview?v=4.0.5&p=RDK+S100)
from [S600](https://developer.d-robotics.cc/rdk_s_doc/Advanced_development/toolchain_development/algorithm_toolchain/overview?v=5.1.0&p=RDK+S600).
The `-v /workspace` mount exposes the checkpoint, ONNX file, calibration
images, and output directory to the container. Run the mapper commands below
inside that container from `/workspace`.

<a id="export"></a>
## Export the ONNX graph

Set up the Ultralytics training/export environment first: clone
[ultralytics/ultralytics](https://github.com/ultralytics/ultralytics.git) and
follow the official [Quick Start](https://docs.ultralytics.com/quickstart/)
and [training](https://docs.ultralytics.com/modes/train/) documentation
(see [Docker install](https://docs.docker.com/engine/install/) for a
containerized setup). Officially released pretrained weights can be fetched
directly, e.g.
`wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt`.
For host pip installs, the
[Aliyun PyPI mirror](https://mirrors.aliyun.com/pypi/simple/) is available.

For a generic Ultralytics detector, choose the target so the shared exporter
uses the target's opset default. X5 uses opset 11; the S targets use
opset 19. The `--opset` and `--optse` spellings are equivalent and an
explicit value wins.

```bash
# YOLOv8/YOLO11-style DFL detector for X5.
python samples/vision/ultralytics_yolo/conversion/export_monkey_patch.py \
  --platform x5 --pt /models/yolo11n.pt --require-local --opset 11

# The same graph family for S600.
python samples/vision/ultralytics_yolo/conversion/export_monkey_patch.py \
  --platform s600 --pt /models/yolo11n.pt --require-local --opset 19
```

The generic exporter loads `ultralytics.YOLO`, applies the sample's BPU
monkey-patch to the model head, and calls `model.export(format='onnx',
simplify=False, opset=...)`. Ultralytics normally writes the ONNX result next
to the checkpoint. Confirm the actual path before starting the mapper; the
mapper does not guess a similar file.

YOLO26 detection has a separate graph exporter because its head emits three
NHWC classification tensors and three direct four-channel LTRB tensors. The
platform defaults are X5 `opset=11, simplify=0` and S `opset=19, simplify=0`.

X5 exports disable ONNX simplification by default. Folding Split/Concat with onnxslim 0.1.100 can cause the compiler to add CPU dequantization tasks for unused Split outputs. Keep the default and avoid simplifying the exported model again when using the original OE image.

```bash
python samples/vision/ultralytics_yolo/conversion/export_monkey_patch.py \
  --family yolo26 --task detect --platform x5 \
  --pt /models/yolo26n.pt --require-local \
  --output /models/yolo26n_det_bpu.onnx

python samples/vision/ultralytics_yolo/conversion/export_monkey_patch.py \
  --family yolo26 --task detect --platform s600 \
  --pt /models/yolo26n.pt --require-local \
  --output /models/yolo26n_det_bpu.onnx
```

For direct use, the equivalent script is
`yolo26/export_yolo26_detect_bpu.py` with `--weights`, `--output`, `--imgsz`,
`--platform`, `--opset`, `--simplify`, and optional `--require-local`. A failed
exporter returns an error.

Run all Python examples from the repository root. The generic exporter patches the head type found in the checkpoint; `--task` does not turn detection weights into classification/segmentation weights. YOLO26 dispatches through `--family yolo26 --task...` to dedicated scripts, with default image size 224 for cls and 640 for other tasks. Export recipes:

```bash
python samples/vision/ultralytics_yolo/conversion/export_monkey_patch.py \
  --family yolo26 --task cls --platform x5 \
  --pt /models/yolo26n-cls.pt --imgsz 224 --output /models/yolo26n_cls_bpu.onnx
python samples/vision/ultralytics_yolo/conversion/export_monkey_patch.py \
  --family yolo26 --task seg --platform x5 \
  --pt /models/yolo26n-seg.pt --imgsz 640 --output /models/yolo26n_seg_bpu.onnx
python samples/vision/ultralytics_yolo/conversion/export_monkey_patch.py \
  --family yolo26 --task pose --platform x5 \
  --pt /models/yolo26n-pose.pt --imgsz 640 --output /models/yolo26n_pose_bpu.onnx
python samples/vision/ultralytics_yolo/conversion/export_monkey_patch.py \
  --family yolo26 --task obb --platform x5 \
  --pt /models/yolo26n-obb.pt --imgsz 640 --output /models/yolo26n_obb_bpu.onnx
```

YOLO26 cls/seg/pose/obb exporters do not accept `--require-local`. Check that the absolute checkpoint paths exist before running; do not pass that flag to these four scripts.

Every YOLO26 task exporter applies `yolo26/batch_flex.py` after export: internal
attention `Reshape` targets accept batch eight for PTQ calibration, while graph
inputs and outputs stay static batch one. The adapter rewrites only recognized
attention `Reshape` target constants, validates the ONNX and writes it back
atomically, and fails closed when no matching node exists or a shape constant
is shared unsafely. It does not change the calibration image list or count;
mapper `--jobs` is compiler parallelism, not the calibration batch. Treat an
artifact as batch-eight calibrated only when its toolchain log shows calibration
at batch eight without a reset to one.

Pass the generated ONNX to the mapper below, adding `--family yolo26` for YOLO26. Expected input is static batch-one float32 NCHW. Detection DFL and direct-LTRB outputs are not interchangeable; segmentation includes mask coefficients/prototypes, pose keypoints, OBB angles, and classification logits with runtime Softmax. Check each exporter's output description and runtime binding rather than inferring compatibility from tensor count alone.

<a id="dataflow"></a>
## DFL-family dataflow: graph outputs and runtime decode

The illustrations below explain the DFL-family deployment pipeline. They
describe the DFL detection protocol (YOLOv5u/v8/v9/v10/11/12/13) and its
segmentation/pose extensions. YOLO26 detection has no diagram here; its
protocol difference is scoped at the end of this section.

### Object detection (DFL)

![](./imgs/ultralytics_yolo_detect_dataflow.png)

In the standard processing flow, the scores, categories, and xyxy coordinates
of all 8400 bounding boxes (bbox) are fully computed so that loss can be
calculated together with the ground truth during training. During deployment,
only bbox results that meet the score threshold need to be preserved, so there
is no need to fully compute all 8400 bbox results.

The optimization mainly uses the monotonicity of the Sigmoid function to
filter candidates before computing them. The same "filter first, then
compute" idea is also used in the DFL and feature decoding stages, saving a
large amount of computation and reducing inference latency.

- **Classification branch: ReduceMax operation**

ReduceMax obtains the maximum value on a specified dimension. In the YOLO
detection head, it finds the maximum among the 80 class scores of each of the
8400 grid cells. The operation is performed on the C dimension and outputs
the maximum value, not the index of that maximum.

The Sigmoid function is monotonic, so the relative ordering of the 80 scores
does not change before and after Sigmoid:

$$Sigmoid(x)=\frac{1}{1+e^{-x}}$$

$$Sigmoid(x_1) > Sigmoid(x_2) \Leftrightarrow x_1 > x_2$$

The position of the maximum value output by the model is therefore the
position of the final maximum score, and applying Sigmoid to that output
value yields the maximum class score of the float model:
$\operatorname{Sigmoid}(\max \mathrm{logits}) = \max \operatorname{Sigmoid}(\mathrm{logits})$.
The argmax ordering agrees before and after Sigmoid; the raw output value
itself is a logit, not yet a probability.

- **Classification branch: Threshold(TopK) operation**

Threshold(TopK) filters the grid cells that meet the threshold requirement.
It operates on the 8400 grid cells along the H/W dimensions; implementations
may flatten H/W for convenience, which does not change the semantics. Assume
the raw score of one class on a grid cell is $x$, the value after Sigmoid is
$y$, and the threshold is $C$. The necessary and sufficient condition for
this score to qualify is:

$$y=Sigmoid(x)=\frac{1}{1+e^{-x}}>C$$

which can be transformed into:

$$x > -ln\left(\frac{1}{C}-1\right)$$

This operation obtains the indices of the qualifying grid cells and their
corresponding maximum values. After Sigmoid, each maximum value is the class
score of that grid cell.

- **Classification branch: GatherElements and ArgMax operations**

Using the indices produced by Threshold(TopK), GatherElements extracts the
qualifying grid cells, and ArgMax determines which of the classes carries the
maximum, producing the class id of each selected grid cell.

- **Bounding box branch: GatherElements operation**

Using the same grid-cell indices, GatherElements extracts the corresponding
bbox information and obtains bbox features with shape `1×64×k×1`.

- **Bounding box branch: DFL (SoftMax + Conv)**

Each grid cell uses 4 numbers to describe the bbox position. The DFL
structure provides 16 estimates for the offset of one side relative to the
cell (anchor) position. These 16 estimates are passed through SoftMax, and
the expected value is calculated by convolution. This is a core Anchor-Free
design: each grid cell predicts exactly one bounding box. For one side
offset, assume the 16 estimates are $l_p$, where $p=0,1,...,15$. The offset
is calculated as:

$$\hat{l} = \sum_{p=0}^{15}{\frac{p·e^{l_p}}{S}}, S =\sum_{p=0}^{15}{e^{l_p}}$$

- **Bounding box branch: Decode (dist2bbox / ltrb2xyxy)**

This operation decodes the ltrb description of each bounding box into an
xyxy description. ltrb represents the distances of the left, top, right, and
bottom sides from the grid-cell center:

![](./imgs/ltrb2xyxy.jpg)

For an input size $Size=640$ and feature level $i$ ($i=1, 2, 3$) with
downsampling factor $Stride(i)$, YOLOv8-Detect uses $Stride(1)=8$,
$Stride(2)=16$, $Stride(3)=32$, corresponding to feature map sizes
$n_i = Size/Stride(i)$, i.e. $n_1 = 80$, $n_2 = 40$, $n_3 = 20$, and
$n_1^2+n_2^2+n_3^2=8400$ grid cells in total. For the cell at column $x$,
row $y$ of level $i$ ($x$ counts along the horizontal axis and $y$ along the
vertical axis; $x,y \in [0, n_i)\cap Z$, with $Z$ the integers), the
ltrb-to-xyxy conversion is:

$$x_1 = (x+0.5-l)\times{Stride(i)},\quad y_1 = (y+0.5-t)\times{Stride(i)}$$

$$x_2 = (x+0.5+r)\times{Stride(i)},\quad y_2 = (y+0.5+b)\times{Stride(i)}$$

The final detection results are the class (id), score, and position (xyxy).

**Where these stages run in this sample.** The exported graph stops at the
per-stride messages drawn at the top of the figure — NHWC classification
logits (`1×80×80×80` at stride 8, `1×40×40×80` at 16, `1×20×20×80` at 32
for an 80-class model; a custom class count changes the 80) and DFL box
logits (`...×64`) — and the runtime performs the ReduceMax /
threshold-filter / gather / ArgMax, DFL SoftMax-plus-expected-bin, and
dist2bbox stages, followed by class-wise NMS where the selected binding
requires one, in its Python post-processing (`decode_dfl` in
`runtime/python/detect.py`; protocol in the
[detection input/output](../runtime/python/README.md#detection-io)
section). The S-series YOLOv10
binding is the NMS-free exception: it reuses the same decode stages with
`nms='none'` fixed (see the [runtime
README](../runtime/python/README.md)). The runtime consumes
already-dequantized floating outputs: integer tensors or SCALE quantization
metadata fail at binding, and no manual output dequantization step exists.

### Instance segmentation (DFL families)

![](./imgs/ultralytics_yolo_seg_dataflow.png)

Instance segmentation extends the object detection flow. After bbox results
that meet the requirement are selected from the detection branch, two
GatherElements operations extract that grid cell's 32 mask coefficients,
which are linearly combined with the prototype branch output (a weighted
sum, drawn as MatMul; prototypes are `1×160×160×32`, i.e. stride 4) to
generate the instance masks. The ReduceMax, Threshold(TopK), GatherElements,
DFL, and Decode optimizations of the detection branch therefore still apply.
The runtime performs the same coefficient–prototype combination
in post-processing on floating heads (`decode_segmentation` in `runtime/python/segment.py`).

### Pose estimation (DFL families)

![](./imgs/ultralytics_yolo_pose_dataflow.png)

> **Pose head channels.** The pose head exports one class channel
> (single-class person models) and `3 × 17 = 51` keypoint channels per grid
> cell for the 17 COCO keypoints.

Ultralytics YOLO Pose keypoints are based on the object detection result.
The COCO keypoint definitions:

```python
COCO_keypoint_indexes = {
    0: 'nose',
    1: 'left_eye',
    2: 'right_eye',
    3: 'left_ear',
    4: 'right_ear',
    5: 'left_shoulder',
    6: 'right_shoulder',
    7: 'left_elbow',
    8: 'right_elbow',
    9: 'left_wrist',
    10: 'right_wrist',
    11: 'left_hip',
    12: 'right_hip',
    13: 'left_knee',
    14: 'right_knee',
    15: 'left_ankle',
    16: 'right_ankle'
}
```

The object detection part of the Pose model is the same as the Detect model,
and the pose head adds one per-cell feature map. Under the published
17-keypoint COCO contract, the binding requires one class channel plus
`3 × 17 = 51` keypoint channels per cell: each keypoint has an x/y
coordinate relative to that feature level's downsampling factor, plus a
visibility score (`runtime/python/pose.py` binds `cls` with 1 channel and
`kpts` with `3 × nkpt`; the binding fixes `nkpt = 17`). After the
detection branch selects a cell, the DFL decode computes each keypoint's
model-input position as `(raw_xy × 2 + anchor − 0.5) × stride`, where
`anchor` is the cell's half-integer center (`decode_kpts` in
`utils/py_utils/postprocess.py`); `inverse_points`, together
with `inverse_boxes`, then restores original-image geometry from the
model-input letterbox, and Sigmoid converts the keypoint visibility logits
into scores (`decode_pose` in `runtime/python/pose.py`). For comparison, the YOLO26 direct-LTRB pose
branch uses `(raw_xy + anchor) × stride`, without the DFL ×2 form. The
runtime decodes these heads in post-processing (`decode_pose`).

### YOLO26 direct-LTRB difference

The two box diagrams above describe the **DFL protocol only**; they do not
describe YOLO26. YOLO26 detection exports three NHWC classification tensors
plus three **direct four-channel LTRB** tensors (`[1,Hs,Ws,4]`, not
`[1,Hs,Ws,64]`): the four channels are already the left/top/right/bottom
distances in cell units, so the DFL SoftMax + 16-bin expectation stage does
not exist in that protocol. The `ltrb2xyxy.jpg` illustration belongs to the
DFL protocol's decode. The YOLO26 decoder takes the maximum class in
raw-logit space, applies Sigmoid to the selected class only, converts the
four distances using the same cell-center grid geometry, and then applies
the shared class-wise NMS (`decode_ltrb`). DFL and direct-LTRB artifacts are
not interchangeable, as stated in the export section above and in the
[detection input/output](../runtime/python/README.md#detection-io) section
of the runtime guide.

<a id="calibration"></a>
## Calibration data preparation

Put 20–50 representative input images in a calibration directory. The shared
workflow converts each image from BGR to RGB, resizes it to the static ONNX
width and height, transposes HWC to NCHW, and writes float32 data. X5 writes
the byte-for-byte RGB tensor to `*.rgbchw`; S writes a NumPy `*.npy` tensor
after dividing by 255. This is a compiler calibration representation. Runtime
NV12 packing still follows the selected board input binding.

<a id="compile"></a>
## Compile

Run the dispatcher from the repository root (the platform helper entry
supplies the same platform argument):

```bash
# X5 -> hb_mapper makertbin, bayes-e, .bin
python samples/vision/ultralytics_yolo/conversion/mapper.py \
  --platform x5 \
  --onnx /models/yolo11n.onnx \
  --cal-images /datasets/calibration \
  --output-dir /models/compiled

# S100 -> hb_compile, nash-e, .hbm
python samples/vision/ultralytics_yolo/conversion/mapper.py \
  --platform s100 --march nash-e \
  --onnx /models/yolo11n.onnx \
  --cal-images /datasets/calibration \
  --output-dir /models/compiled

# S100P/S600 use nash-m/nash-p respectively.
python samples/vision/ultralytics_yolo/conversion/mapper.py \
  --platform s600 --march nash-p \
  --onnx /models/yolo11n.onnx \
  --cal-images /datasets/calibration \
  --output-dir /models/compiled
```

<a id="v9-direct-seg"></a>
### YOLOv9c/e instance segmentation with direct box distances

Run from the repository root. Install PyTorch, ONNX and ONNX Runtime in the export environment with Ultralytics 8.4.249 and OpenCV. Obtain `yolov9c-seg.pt` or `yolov9e-seg.pt` from [upstream](UPSTREAM_NOTICE.md). The exporter checks its pinned SHA-256 before loading. For e, change the weight and output names and pass `--disable-mkldnn`. Use a new directory per run.

```bash
python3 -m samples.vision.ultralytics_yolo.conversion.export_v9_seg \
  --weights /models/yolov9c-seg.pt --opset 17 --output "$WORK_DIR/v9c" \
  --test-image samples/vision/ultralytics_yolo/test_data/bus.jpg \
  --annotation "$COCO_ROOT/annotations/instances_val2017.json"
```

In the target OpenExplorer container, mount the repository, export, calibration images and validation set. Use a separate pool of training images. The compiler wrapper checks for overlap by SHA-256 and filename, then generates YAML for the selected target. It uses INT8, two jobs, linear letterboxing with truncated dimensions and padding 127. X5 uses raw float32 RGB and S targets use normalized NPY. YOLOv9e-Seg on X5 uses maximum calibration (`calibration_type: max`, `max_percentile: 1.0`). YOLOv9c-Seg on X5 and both variants on S targets use automatic calibration.

| Platform | Opset | March | Compiler |
|---|---|---|---|
| x5 | 11 | bayes-e | hb_mapper O3 |
| s100 | 17 | nash-e | hb_compile O2 |
| s100p | 17 | nash-m | hb_compile O2 |
| s600 | 17 | nash-p | hb_compile O2 |

```bash
python3 -m samples.vision.ultralytics_yolo.conversion.compile_v9_seg \
  --platform s600 --onnx "$WORK_DIR/v9c/model.onnx" --manifest "$WORK_DIR/v9c/manifest.json" \
  --cal-images "$CAL_IMAGES" --val-images "$COCO_ROOT/val2017" --output "$WORK_DIR/v9c-s600"
```

Check `conversion-manifest.json`, the generated YAML under `work/` and the OE report. Require ten NHWC float32 outputs, three sets of class, distance and coefficient maps (80/4/32 channels) plus a 160 × 160 × 32 prototype. Verify each compiled product on its target before use.

<a id="validation"></a>
## Post-conversion validation

After the mapper succeeds, copy the target artifact to the matching board and
run the shared runtime with that exact path. For example, the S600 output from
the command above is `/models/compiled/yolo11n_nashp_640x640_nv12.hbm`:

```bash
# On an S600 board, from the repository root:
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform s600 --family yolo11 --task detect \
  --model-path /models/compiled/yolo11n_nashp_640x640_nv12.hbm \
  --test-img samples/vision/ultralytics_yolo/test_data/bus.jpg \
  --img-save-path /tmp/yolo11n-s600.jpg
```

Use `--platform x5` and the `.bin` name for X5, or `--platform s100`/`s100p`
and the corresponding `.hbm` name for the other Nash targets. A successful
compile does not bypass runtime input/output binding; the board still checks
the artifact metadata and the DFL or direct-LTRB contract before inference.

Quick artifact inspection without running the full runtime:

```bash
# X5 (in the OE environment)
hb_model_info yolo11n_bayese_640x640_nv12.bin
# S-series (on the board)
hrt_model_exec model_info --model_file yolo11n_detect_nashm_640x640_nv12.hbm
hrt_model_exec perf --model_file yolo11n_detect_nashm_640x640_nv12.hbm --thread_num 1
```

If copied files have unexpected ownership on
the host, check file owners or run `sudo chown -R`; use optimization level
`O0`, `O1` or `O2` — `O3` is not supported on Nash.

The generic exporter and YOLO26 detection exporter accept `--require-local` when the checkpoint must already exist; without it the
script preserves Ultralytics' ability to resolve a known bare model name.

The generic and YOLO26 mapper paths call the same
`conversion/workflow.py` functions. `mapper_x5.py` and `yolo26/mapper_x5.py`
select the X5 profile. `mapper_s.py` and `yolo26/mapper_s.py` select the Nash
profile and retain `--march`. The workflow still keeps the target protocol
differences in the generated YAML:

* X5 invokes `hb_mapper makertbin --config config.yaml --model-type onnx`,
  uses `bayes-e`, raw RGB/NCHW calibration, and adds the Softmax int8
  optimization (plus `set_all_nodes_int16` for `--quantized int16`).
* S invokes `hb_compile --config config.yaml`, uses the requested Nash march,
  normalized NumPy calibration, and adds `input_no_padding` and
  `output_no_padding`. `--quantized int16` adds the S `quant_config` model
  and output type settings.

The generated config is written inside a unique child of `--ws` (the option
is a workspace parent). Successful runs remove that child unless
`--save-cache` is set. A failed compiler run keeps the child and its config,
calibration files, and logs for diagnosis. The workflow refuses to overwrite
an existing artifact unless `--overwrite` is explicit, and it never removes a
user-supplied workspace parent, input model, calibration pool, or output
directory.

<a id="artifacts"></a>
## Output names and paths

With an ONNX stem of `yolo11n` and an input of 640×640, the default output
directory is the ONNX directory and the names are:

```text
X5:    yolo11n_bayese_640x640_nv12.bin
S100:  yolo11n_nashe_640x640_nv12.hbm
S100P: yolo11n_nashm_640x640_nv12.hbm
S600:  yolo11n_nashp_640x640_nv12.hbm
```

`--output-dir` changes only the final artifact and compiler log location. A
successful X5 run can leave `hb_mapper_makertbin.log`; an S run can leave
`hb_compile.log`. With `--save-cache`, inspect `config.yaml`, the calibration
directory, and `bpu_model_output/` under the reported unique workspace child.

## Conversion scripts and APIs

Conversion scripts and entry points:

```text
export_monkey_patch.py
  ├─ generic detector -> Ultralytics YOLO export with shared patch
  └─ YOLO26 detect    -> yolo26/export_yolo26_detect_bpu.py

mapper.py -> mapper_x5.py / mapper_s.py
          -> yolo26/mapper_x5.py / mapper_s.py when --family yolo26
          -> workflow.py
             inspect_onnx -> calibration_images/select_calibration_images
             -> prepare_calibration -> render_config -> compiler -> artifact/log move
```

The mapper dispatcher accepts the published `--family` values for detection,
segmentation, pose, classification and OBB, and selects each task's workflow.

YOLOv8/YOLO11 detection uses the three-level DFL output contract.
YOLO26 detection uses direct LTRB and is not interchangeable with DFL. Export
and compile the custom graph, then run the runtime binding check to inspect its
input/output shapes and dtypes before board inference. See the
[detection input/output](../runtime/python/README.md#detection-io) section
of the runtime README for the runtime detection protocol.

## Troubleshooting

* **`hb_mapper` or `hb_compile` is unavailable:** source the matching
  OpenExplorer environment and rerun its version/help command. The board image
  is not a compiler environment.
* **ONNX input is dynamic, not float32, or has multiple inputs:** export a
  static batch-one NCHW graph. The mapper stops before writing
  calibration data when the input contract is unknown.
* **No calibration images:** use JPG/JPEG/PNG files directly in
  `--cal-images`; files with other extensions are ignored. Use
  `--cal-sample false` to retain the full pool, or change
  `--cal-sample-num` for sampling.
* **`--platform` and `--march` disagree:** use `x5` without a Nash march, or
  pair S100/S100P/S600 with `nash-e`/`nash-m`/`nash-p`.
* **Existing artifact:** choose a new `--output-dir` or pass `--overwrite`
  after checking that replacing the artifact is intended.
* **Compiler failed:** rerun with `--save-cache`; inspect the unique workspace
  `config.yaml`, calibration files, and compiler log. A failed workspace is
  retained by default for this purpose.

<a id="ultralytics-rdk-export"></a>
## Ultralytics official RDK export (format="rdk") and Ultralytics Platform

### Export route comparison

| Export route | Supported boards | Host environment | Output artifacts | Board dependencies | Compatibility with this repository's runtime |
| --- | --- | --- | --- | --- | --- |
| Model Zoo native pipeline (`export_monkey_patch.py` + `mapper.py`) | `RDK X5, S100, S100P, S600` | Training/export environment + X5/S OE Docker (or X5 `rdkx5-yolo-mapper`) | Single `.bin` (X5) or `.hbm` (S), NV12 input + NHWC raw-head output | Python uses hbm_runtime (plus runtime/python deps); C++ uses board DNN SDK / OpenCV (and hbucp on S-series); neither requires ONNX Runtime | Natively compatible with this repository's `runtime/{python,cpp}/` and `evaluator/` |
| Ultralytics local `format="rdk"` | `RDK X5 only (bayes-e, INT8)` | x86-64 Linux + `ultralytics>=8.4.236` + isolated Python 3.10 venv (`rdkx5-yolo-mapper`) | `<model>_rdk_model/` directory (`<model>.bin` + `metadata.yaml` + optional `tail.onnx`) | `detect/segment/pose/obb` require `hbm_runtime` + `onnxruntime`; `classify/depth/semseg` have no `tail.onnx` | X5 Python accepts the directory, `metadata.yaml` or a sibling `.bin` and infers the task unless specified. Standalone `.bin` files, C++, S100/S100P/S600 and the evaluator require the native pipeline. |
| Ultralytics Platform cloud export | `RDK X5 only (bayes-e, INT8)` | No local toolchain (browser-based cloud compilation) | Same packaged archive as above | Same as above | X5 Python accepts the directory, `metadata.yaml` or a sibling `.bin` and infers the task unless specified. Standalone `.bin` files, C++, S100/S100P/S600 and the evaluator require the native pipeline. |

### 1. Local one-step export (`format="rdk"`, RDK X5 only)

On x86-64 Linux, install `rdkx5-yolo-mapper` in a separate Python 3.10
virtual environment (to avoid conflicts between its pinned older dependencies
and the newer `ultralytics` package), and add its `bin/` directory to `PATH`;
install `ultralytics>=8.4.236`, `onnx`, `onnxslim`, and `onnxruntime` in the
main export environment:

```bash
python3.10 -m venv rdk-mapper
rdk-mapper/bin/pip install rdkx5-yolo-mapper
export PATH="$PATH:$PWD/rdk-mapper/bin"
hb_mapper --version
```

Export command (CLI and Python):

```bash
yolo export model=yolo26n.pt format=rdk data=coco8.yaml
```

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
model.export(format="rdk", data="coco8.yaml")
```

`format="rdk"` enables INT8 quantization automatically. `data=coco8.yaml` is
suitable only for pipeline smoke testing; production deployment should use a
dataset configuration with at least 300 representative images. It
covers all seven Ultralytics vision tasks (detect, segment, semseg, depth,
classify, pose, obb). Exported artifacts can be checked locally on x86-64
Linux with `rdkx5-sim`.

### 2. Ultralytics Platform cloud export (no local environment, RDK X5 only)

No local Linux setup, Python 3.10 environment, or `hb_mapper` is required:
open the **Export** tab of a trained or hosted model in Ultralytics Platform,
select **D-Robotics RDK**, and let the cloud worker complete INT8 compilation
using the task's default calibration dataset, then download the
`<model>_rdk_model/` archive directly.

### 3. Artifact layout and compatibility boundaries with this repository's runtime

The exported `<model>_rdk_model/` directory contains:

- `<model>.bin`: NV12 input, BPU INT8 model.
- `metadata.yaml`: class names (`names`), `task`, `imgsz`, `stride`, and
  export parameters.
- `tail.onnx`: for `detect/segment/pose/obb`, box decoding and postprocessing
  are split out and executed on CPU FP32 ONNX Runtime;
  `classify/depth/semseg` do not generate `tail.onnx`.

Important notes (to avoid pitfalls):

- `format="rdk"` is an export-only integration; you cannot directly run
  inference/validation on desktop with `YOLO("<model>_rdk_model")`.
- **Keep the exported files together.** Without a sibling `metadata.yaml`,
  Python uses the native NHWC binding for the `.bin` and would apply Softmax
  twice for classification.
  - For detection/segmentation/pose/OBB, the `.bin` outputs intermediate head
    tensors (such as `out0..outN`) for `tail.onnx` to consume, and does not
    satisfy this repository's NHWC DFL / direct-LTRB binding;
  - Classification outputs class probabilities directly with shape
    `(1, C, 1, 1)` (for example, `(1, 1000, 1, 1)` for 1000-class ImageNet
    models), whereas this repository's native classification path expects raw
    logits and applies Softmax at runtime.
- On RDK X5, run `runtime/python/main.py --platform x5 --model-path <path>`.
  Pass `<model>_rdk_model/`, its `metadata.yaml` or a sibling `.bin`.
  Omit `--task` to infer the task from metadata. Keep `tail.onnx` in the same
  directory for `detect/seg/pose/obb`. The `cls` task rejects it.
  See the [Python runtime guide](../runtime/python/README.md#rdk-bundle).
- Standalone `.bin` files without metadata, C++ Runtime, S100/S100P/S600,
  this repository's evaluator, `semantic`/`depth`
  tasks, INT16 quantization, or custom calibration policies still use the
  Model Zoo native conversion flow above.

Official reference: <https://docs.ultralytics.com/integrations/rdk/>.


## S100 YOLOv13 iMoonLab export and quantization

This recipe exports the iMoonLab detection head as six NHWC tensors and compiles an S100 NV12 HBM. The quantized box outputs retain their compiler scale metadata; inspect the model before selecting a runtime decoder. Commands in this section run in an external iMoonLab clone and the matching S OE environment.

### Build Environment

Run model conversion on an x86 Linux host inside the OpenExplorer environment instead of installing the toolchain on the board.

- OE resource entry point (Docker + OE dev package): <https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview>
- OE toolchain online manual: <https://toolchain.d-robotics.cc/>

#### 1. Install Docker

```bash
sudo docker --version
sudo docker run --rm hello-world
```

#### 2. Load the offline image

Download the CPU Docker image for the RDK S100 series from the OE resource page, then load it:

```bash
sudo docker load -i ai_toolchain_ubuntu_22_s100_xxx.tar
```

#### 3. Start the container

```bash
sudo docker run -it --rm \
  --network host \
  --shm-size=15g \
  -v "$(pwd)":/workspace \
  --workdir /workspace \
  <docker-image-name> /bin/bash
```

### Conversion Flow

#### 1. Prepare the training environment and weights

YOLOv13 ONNX export must be performed in the iMoonLab/Ultralytics training environment. The source `.pt` weights should come from the official training flow or the official release weights.

```bash
git clone https://github.com/iMoonLab/yolov13.git
cd yolov13
wget https://github.com/iMoonLab/yolov13/releases/download/yolov13/yolov13n.pt
```

Training instructions:

- <https://docs.ultralytics.com/modes/train/>

No code changes and no `forward` changes are required during training.

#### 2. Export ONNX

It is recommended to uninstall the `ultralytics` package installed via `pip` or `conda` first, so the source tree you edit is the one that is actually imported.

```bash
conda list | grep ultralytics
pip list | grep ultralytics
conda uninstall ultralytics
pip uninstall ultralytics
```

To verify which `ultralytics` path is imported:

```python
import ultralytics
print(ultralytics.__path__)
```

Then edit `ultralytics/nn/modules/head.py` and replace `Detect.forward` so that each feature level emits separate classification and box tensors, for a total of 6 outputs:

```python
def forward(self, x):
    result = []
    for i in range(self.nl):
        result.append(self.cv3[i](x[i]).permute(0, 2, 3, 1).contiguous())
        result.append(self.cv2[i](x[i]).permute(0, 2, 3, 1).contiguous())
    return result
```

If the exported output order is reversed compared with the reference model, swap the append order of `cv2` and `cv3` and export again:

```python
def forward(self, x):
    result = []
    for i in range(self.nl):
        result.append(self.cv2[i](x[i]).permute(0, 2, 3, 1).contiguous())
        result.append(self.cv3[i](x[i]).permute(0, 2, 3, 1).contiguous())
    return result
```

Then export ONNX:

```python
from ultralytics import YOLO
YOLO('yolov13n.pt').export(imgsz=640, format='onnx', simplify=False, opset=19)
```

If you hit `No module named onnxsim`, install the dependency. If the exported ONNX IR version is too high, keeping `simplify=False` is acceptable.

#### 3. Prepare calibration data

Prepare 20 to 50 images that cover the target scenes for PTQ calibration. The OE development package also provides related examples for calibration data preparation.

### Conversion Reference

ONNX export
PTQ config generation

#### 4. Confirm dequant node removal names

Open the exported ONNX in Netron:

- <https://netron.app/>

Locate the three outputs shaped `[1, 80, 80, 64]`, `[1, 40, 40, 64]`, and `[1, 20, 20, 64]`, then fill the corresponding node names into `remove_node_name` in the YAML. A practical rule is to inspect the Dequantize nodes associated with `64 = 4 * REG`, but the exact names depend on the Ultralytics version and must be checked from your export.

![Netron example](https://raw.githubusercontent.com/D-Robotics/rdk_model_zoo/d2d2a4e0a898697bdfe5f68a9740a8c7d7cad57d/platforms/s/samples/vision/yolov13_imoonlab/test_data/netron_conv_example.jpeg)

Reference YAML snippet:

```yaml
model_parameters:
  onnx_model: 'ultralytcs_YOLO.onnx'
  march: nash-e
  layer_out_dump: False
  working_dir: 'ultralytcs_YOLO_output'
  output_model_file_prefix: 'ultralytcs_YOLO'
  remove_node_name: "/model.32/cv2.0/cv2.2.2/Conv;/model.32/cv2.1/cv2.1.2/Conv;/model.32/cv2.2/cv2.2.2/Conv;"
```

#### 5. Compile HBM

```bash
hb_compile --config config_yolov13_detect_nv12.yaml
```

Save the complete S100 configuration below as `config_yolov13_detect_nv12.yaml` in the export directory. Prepare RGB float32 calibration tensors at the configured `cal_data_dir`, or replace that path with your prepared directory.

```yaml
model_parameters:
  onnx_model: 'yolov13n.onnx'
  march: nash-e  # S100: nash-e, S100P: nash-m.
  layer_out_dump: False
  working_dir: 'bpu_outputs'
  output_model_file_prefix: 'yolo13n_detect_nashe_640x640_nv12'
  remove_node_name: "/model.32/cv2.0/cv2.2.2/Conv;/model.32/cv2.1/cv2.1.2/Conv;/model.32/cv2.2/cv2.2.2/Conv;"  # Depend on your onnx model.
  # Reference remove_node_name
  # YOLOv13n: /model.32/cv2.0/cv2.2.2/Conv;/model.32/cv2.1/cv2.1.2/Conv;/model.32/cv2.2/cv2.2.2/Conv;
  # YOLOv13s: /model.32/cv2.0/cv2.0.2/Conv;/model.32/cv2.1/cv2.1.2/Conv;/model.32/cv2.2/cv2.2.2/Conv;
  # YOLOv13l: /model.32/cv2.0/cv2.0.2/Conv;/model.32/cv2.1/cv2.1.2/Conv;/model.32/cv2.2/cv2.2.2/Conv;
  # YOLOv13x: /model.32/cv2.0/cv2.0.2/Conv;/model.32/cv2.1/cv2.1.2/Conv;/model.32/cv2.2/cv2.2.2/Conv;
input_parameters:
  input_name: ''
  input_type_rt: 'nv12'
  input_type_train: 'rgb'
  input_layout_train: 'NCHW;'
  input_shape: ''
  norm_type: 'data_scale'
  mean_value: ''
  scale_value: 0.003921568627451
calibration_parameters:
  cal_data_dir: '/open_explorer/calibration_data_rgb_f32_640'
  cal_data_type: 'float32'
  calibration_type: 'default'
  quant_config: {"op_config": {"softmax": {"qtype": "int8"}}}
compiler_parameters:
  extra_params: {'input_no_padding': True, 'output_no_padding': True}
  jobs: 8
  compile_mode: 'latency'
  debug: True
  advice: 1
  optimize_level: 'O2'
```

```bash
hb_compile --config config_yolov13_detect_nv12.yaml
hrt_model_exec model_info --model_file bpu_outputs/yolo13n_detect_nashe_640x640_nv12.hbm
```

<a id="known-gaps"></a>
## Additional preparation

- Calibration images are not bundled; supply your own pool. The 20–50 image guidance is a script recommendation. Defaults are `--cal-sample true --cal-sample-num 20`; `--cal-sample false` uses the whole eligible image pool.
- `--quantized` defaults to int8, with int16 available; `--jobs` defaults to 16 and `--save-cache` to false. Inspect target-specific optimization choices using `mapper.py --platform x5 --toolchain-help` or the appropriate S target. Use the compiler version specified for the selected target.
- The container images linked in this guide are documented environment examples; select an image matching your target's toolchain requirements.
- Validate fresh artifacts with the binding check, a matching-board inference run and applicable dataset/reference comparisons (see [Validation](#validation)).

### YOLOv8x-Pose-P6

Run from the repository root with yolov8x-pose-p6.pt from the official v8.4.0 assets. The exporter verifies the checkpoint digest, compares decoded predictions from the twelve raw outputs with the original model and checks each ONNX output. Use opset 11 on X5 and 17 on S100, S100P and S600, with separate output directories.

```bash
python3 -m samples.vision.ultralytics_yolo.conversion.export_pose_p6 --weights yolov8x-pose-p6.pt --image test.jpg --opset 11 --output p6-11
python3 -m samples.vision.ultralytics_yolo.evaluator.eval_pose_p6 --backend onnx --model p6-11/yolov8x-pose-p6.bpu.onnx --root coco --output p6-float
```

Use 1280×1280 letterboxing with padding 127 for calibration and evaluation. Provide val2017 and annotations/person_keypoints_val2017.json. On the board change the backend, model path and output directory. Use `--task pose --score-thres 0.001 --nms-thres 0.7` for C++. The fourth scale uses stride 64. COCO keypoint evaluation keeps the 20 highest-scoring people per image.

If oneDNN rounding affects the parity check, use `--native-cpu` with a fresh output directory. The reference and export both run without oneDNN. The tolerances stay unchanged and the manifest records the backend setting.
