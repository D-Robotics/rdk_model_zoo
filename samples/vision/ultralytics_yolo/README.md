English | [简体中文](README_cn.md)

# Ultralytics YOLO

<a id="overview"></a>

## Overview

This sample provides object detection, instance segmentation, pose estimation, classification and YOLO26 oriented boxes for RDK X5, S100, S100P and S600. YOLO detection heads predict classes and boxes at multiple scales; CPU decoding/filtering restores original-image coordinates. Segmentation, pose and OBB also expose masks, keypoints and angles. Model source project: [Ultralytics](https://github.com/ultralytics/ultralytics).

Python binds inputs by target and selects task protocols by family, sharing preparation, rendering and evaluation. YOLOv5, YOLOE and yolo26_depth use separate sample interfaces.

### COCO detection export and evaluation

Run from the repository root. Use opset 11 for X5 and 17 for S targets. Add `--disable-mkldnn --unfused` for Tinyu. Export checks the checkpoint digest, class order and decoded predictions. The settings below apply to these exports only. For board evaluation use the compiled model and its `--backend` with the same pyramid.

| Model | Input | Strides | Python `--ltrb-pyramid` | C++ `--head` |
|---|---|---|---|---|
| yolov3-tinyu | 640 | 16, 32 | tiny | ltrb-tiny |
| yolov3u, yolov3-sppu, yolov9t, yolov8{n,s,m,l,x}-v8loader | 640 | 8, 16, 32 | p5 | ltrb |
| yolov5{n,s,m,l,x}6u, yolov8x6, yolov8x6-500 | 1280 | 8, 16, 32, 64 | p6 | ltrb-p6 |

For v8loader use the original [v8.2.0 assets](https://github.com/ultralytics/assets/releases/tag/v8.2.0), for example `yolov8n-v8loader.pt`. The exporter checks the file digest and all 80 COCO class names. Keep the full checkpoint name when recording accuracy and performance. Use the commands below with the v8loader file, a fresh output directory and `--ltrb-pyramid p5`.

```bash
python -m samples.vision.ultralytics_yolo.conversion.export_v9t --weights yolov5n6u.pt --opset 11 --annotation coco/annotations/instances_val2017.json --test-image coco/val2017/000000000139.jpg --output n6u
python -m samples.vision.ultralytics_yolo.evaluator.eval_yolo26_coco --model n6u/model.onnx --root coco --ltrb-pyramid p6 --output-dir n6u-fp32
```

### Plate and VisDrone demo weights

Use the [original demo weights](https://github.com/ultralytics/assets/releases/tag/v0.0.0) and omit `--annotation` during export. The converter checks the checkpoint hash and exact label order. For `solutions_ci_parking_model.pt` use `--head visdrone` and 10 classes. For `anpr-demo-model.pt` use `--head plate` and 1 class. The latter detects plates only. Use `--task detect --resize-type 1` with either head. For Python pass the corresponding count to `YOLO26DetectConfig(model_path=path, classes_num=count)`. Read the labels from the manifest and use matching domain annotations for evaluation. The COCO evaluator expects 80 classes.

```bash
python -m samples.vision.ultralytics_yolo.conversion.export_v9t --weights anpr-demo-model.pt --opset 11 --test-image test.jpg --output plate-x5
```

Use the original [validation archive](https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-val.zip). The evaluator keeps the 38,759 valid objects across 548 images, skips rows with score zero and computes COCO bbox AP on the ten categories. Predictions in ignored regions are not suppressed. This protocol differs from VisDrone challenge scoring. For board runs provide the compiled model and add `--backend x5|s100|s100p|s600`.

```bash
python -m samples.vision.ultralytics_yolo.conversion.export_v9t --weights solutions_ci_parking_model.pt --opset 17 --test-image test.jpg --output parking-s
python -m samples.vision.ultralytics_yolo.evaluator.eval_visdrone --archive VisDrone2019-DET-val.zip --model parking-s/model.onnx --output parking-s-fp32
```

### Anchor-based YOLOv3

Use the three checkpoints from the Ultralytics YOLOv5 v7.0 release. Source revision and checkpoint hashes are pinned in `samples/vision/yolov5/conversion/prepare_native.py`. Follow the YOLOv5 calibration procedure for 640 inputs, nearest-neighbor stretch and class-wise NMS. Tiny uses two anchor levels and the other models use three. The u variants use the LTRB workflow above. For board evaluation select the corresponding compiled model and add `--backend x5|s100|s100p|s600`.

| Checkpoint | Export `--variant` | Python `--v3` | C++ `--head` |
|---|---|---|---|
| yolov3.pt | yolov3-v7.0 | base | v3 |
| yolov3-spp.pt | yolov3-spp-v7.0 | spp | v3 |
| yolov3-tiny.pt | yolov3-tiny-v7.0 | tiny | v3-tiny |

```bash
python samples/vision/yolov5/conversion/prepare_native.py export --source v5-v7-source --checkpoint yolov3-tiny.pt --variant yolov3-tiny-v7.0 --calibration v7-cal --output tiny --disable-mkldnn --no-fold --no-ort-optimizations
python -m samples.vision.ultralytics_yolo.evaluator.eval_yolo26_coco --model tiny/model.onnx --root coco --v3 tiny --output-dir tiny-fp32
```

### Open Images V7 export checks

The exporter recognizes the `-oiv7.pt` checkpoints for YOLOv8n/s/m/l/x, YOLOv8x6 and YOLO11s. Use [Google's class table](https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv) to resolve all 601 checkpoint labels and record the corresponding Google IDs in `label_ids`. V7 display names have changed, so CSV row numbers cannot serve as model indices. YOLOv8x6 uses 1280 inputs and the other six use 640. The sample image is for export checks only. The 80-class COCO evaluation and runtime configuration do not apply to these graphs.

```bash
python -m samples.vision.ultralytics_yolo.conversion.export_v9t --weights yolov8n-oiv7.pt --annotation class-descriptions-boxable.csv --test-image coco/val2017/000000000139.jpg --opset 17 --output oiv7-n
```

Select C++ detection head `--head oiv7` or `--head oiv7-p6` for 1280 inputs. Place the three CSVs below in oiv7/ and all 41,620 JPEGs in its validation/ directory. On boards replace onnx with x5, s100, s100p or s600 and provide the corresponding compiled model and export manifest. Use `--start` and `--count` for chunks and separate directories per model and backend. Score the collected files on the host with ultralytics 8.4.153. Flat AP counts group boxes as regular boxes, retains negatives and skips ancestor expansion. It is not comparable to Google Challenge AP.

- `class-descriptions-boxable.csv`
- `validation-images-with-rotation.csv`
- `validation-annotations-bbox.csv`

```bash
module=samples.vision.ultralytics_yolo.evaluator.eval_open_images
python -m "$module" capture --root oiv7 --manifest oiv7-n/manifest.json --directory predictions --model oiv7-n/model.onnx --backend onnx
python -m "$module" score --root oiv7 --manifest oiv7-n/manifest.json --directory predictions
```

On hosts with limited available memory, append `--low-memory` to the score command. It preserves all capture checks and the same Ultralytics flat AP, and reduces peak memory by accumulating compact matches and processing one class and IoU threshold at a time. See the [evaluation guide](evaluator/README.md#open-images-v7-low-memory-scoring).

<a id="directory"></a>
## Directory structure

```text
ultralytics_yolo/
├── conversion/  # Export and quantization configuration
├── evaluator/  # Evaluation commands and metrics
├── model/  # Model files and download scripts
├── runtime/  # Python and native inference implementations
├── test_data/  # Example inputs
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="support-matrix"></a>
## Support matrix

The table lists models published for this sample. Each cell shows the available model sizes; `—` indicates an unpublished combination. See the [evaluation guide](evaluator/README.md) for accuracy and performance.

| Model family | Task | X5 | S100 | S100P | S600 |
|---|---|---|---|---|---|
| YOLOv5u | detect | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x |
| YOLOv8 / YOLO11 | detect / seg / pose / cls | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x |
| YOLOv9 | detect | t/s/m/c/e | t/s/m/c/e | t/s/m/c/e | s/m/c/e |
| YOLOv9 | seg | c/e | c/e | c/e | — |
| YOLOv10 | detect | n/s/m/b/l/x | n/s/m/b/l/x | n/s/m/b/l/x | n/s/m/b/l/x |
| YOLO12 | detect | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x |
| YOLOv13 | detect | n/s/l/x | — | — | — |
| YOLO26 | detect / seg / pose / cls / obb | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x | n/s/m/l/x |

Select a published target/family/task/scale combination from the [model inventory](model/README.md).

How to run:

- Python provides entry points for every family/task combination in the table (see [Quick start](#quickstart)).
- C++ implements a subset; its scope and output requirements are documented in the [C++ guide](runtime/cpp/README.md). Known limitations: the published X5 segmentation, pose and OBB `.bin` artifacts fail the C++ runtime output binding and must run through the Python entry; S-series YOLOv10 is NMS-free while the C++ detect path always applies NMS, so S-series YOLOv10 also uses the Python entry (X5 YOLOv10 uses DFL+NMS).

| Runtime contract | X5 | S100 / S100P / S600 |
|---|---|---|
| Artifact | `.bin` / bayese | `.hbm` / nashe, nashm, nashp |
| NV12 input | One packed buffer | NHWC Y + UV |
| Python detection NMS default | 0.70 | 0.45; YOLOv10 is NMS-free |
| Classification CLI resize | YOLO26 stretch; others letterbox | Stretch |

<a id="prerequisites"></a>
## Prerequisites

Requires a complete checkout, Python 3, NumPy, OpenCV, SciPy and PyYAML; actual inference additionally needs `hbm_runtime` supplied by the matching board image. Use the board image and SDK paired with the selected artifact.

Runtime, download and host conversion environments are separate: C++ needs board development libraries, while ONNX/quantization compilation needs training and OE environments (see the subdirectories). Help/list/dry-run/download can run on a host. Hardware identity comes from the [shared platform registry](../../../docs/release/platforms.json).

<a id="quickstart"></a>
## Quick start

Run from the repository root. Prepare the model with network access, then run on a matching X5 board; the input image is bundled in test_data.

```bash
bash samples/vision/ultralytics_yolo/model/download_model.sh \
  --platform x5 --family yolov8 --task detect --model-size n
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform x5 --family yolov8 --task detect \
  --model-path samples/vision/ultralytics_yolo/model/yolov8n_detect_bayese_640x640_nv12.bin \
  --label-file datasets/coco/coco_classes.names \
  --test-img samples/vision/ultralytics_yolo/test_data/bus.jpg \
  --img-save-path /tmp/yolov8n-x5.jpg
```
For other targets use matching preparation arguments and paths from [model instructions](model/README.md). Explicit `--model-path` never downloads; when omitted, the entry downloads missing default assets. Specify `--family` for custom filenames. `--target` aliases `--platform`; actual inference rejects unknown boards and target mismatches.

Without a board, inspect selections without downloading or inference:

```bash
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform s100 --list-models
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform s600 --family yolo26 --task cls --dry-run
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --target x5 --task detect \
  --asset-id x5:ultralytics_yolo:yolov8n_detect_bayese_640x640_nv12.bin --dry-run
```

<a id="expected-results"></a>
## Expected results

The detection command prints model/input protocol and detections, writes the rendered image to `/tmp/yolov8n-x5.jpg`, and prints `[Saved]` on success. Boxes use original-image pixels and zero-based class IDs. Classification prints Top-K without an image; segmentation/pose/OBB fields are described in the [Python guide](runtime/python/README.md). Example detection visualization:

![Reference detection illustration](test_data/ultralytics_YOLO_Detect_demo.jpg)

S-series detection visualization:

![Reference S delivery detection illustration](test_data/result_detect.jpg)

YOLO26 detection visualization with class IDs and scores:

![Reference S YOLO26 delivery detection illustration](test_data/result_detect_yolo26.jpg)

<a id="entry-points"></a>
## Usage and source entry points

- [model](model/README.md) — Downloads, inventory, paths and digests.
- [runtime/python](runtime/python/README.md) — Task CLI, complete parameters, library integration and stage contracts.
- [runtime/cpp](runtime/cpp/README.md) — Task builds, positional arguments, lifecycle and measurement scope.
- [conversion](conversion/README.md) — Source weights, export, calibration and target compilation.
- [evaluator](evaluator/README.md) — COCO/ImageNet/DOTA task evaluation and reference measurements.
- [test_data](test_data/README.md) — Bundled input images, display-label tables and example visualizations.

In `runtime/python/`, `main.py` is the command-line entry, `cli.py` handles options, published-asset selection and result printing, `backend.py` loads the model and binds tensors, and the task files (`detect.py`/`segment.py`/`pose.py`/`obb.py`/`classify.py`) implement each task's preprocessing, inference and postprocessing. Detection DFL and YOLO26 direct LTRB are separate protocols; see the [detection input/output](runtime/python/README.md#detection-io). Input geometry comes from model metadata or an explicit fallback. YOLO26 OBB uses radians; X5 class-aware NMS/clipping differs from S-series targets.

<a id="license"></a>
## License and provenance

Sample code follows the repository [Apache-2.0 LICENSE](../../../LICENSE). Model weights and upstream training frameworks remain under their own licenses; check them separately. Artifact URLs and publisher SHA-256 values are listed in the manifests.

<a id="readable-example"></a>
<a id="custom-models"></a>
## Custom models

Compile your trained model with the [conversion flow](conversion/README.md),
then run it by path:

```bash
python samples/vision/ultralytics_yolo/runtime/python/main.py \
  --platform x5 --family yolov8 --task detect \
  --model-path /path/to/my_detect_model.bin \
  --classes-num 80 --label-file /path/to/my_classes.names \
  --test-img samples/vision/ultralytics_yolo/test_data/bus.jpg \
  --img-save-path /tmp/custom-detect.jpg
```

- An explicit `--model-path` is used as-is and never downloads; give a custom
  filename an explicit `--family` so the matching task protocol is selected.
- Without `--label-file`, results render class IDs. An explicit label file
  whose entry count differs from the model's class count fails before
  inference; custom detect/seg/obb graphs additionally need the matching
  `--classes-num`.
- The task classes (`YoloDetect`, `YoloSeg`, `YoloPose`, `YOLO26OBB` and
  `YoloCls` in `runtime/python/`) can be called from your own code:
  `predict` accepts an image path or a BGR array. The image-path convenience
  applies to detection; seg/pose/obb/cls take BGR arrays.
- Dataset scoring goes through the [evaluator](evaluator/README.md); further
  integration examples are collected in
  [docs/architecture/model-examples.md](../../../docs/architecture/model-examples.md).

### YOLO26 Objects365v1 detection

Run from the repository root with n/s/m/l/x pretrained weights. Use opset 11 for X5 or 17 for S100, S100P and S600. Use a fresh output directory. The exporter selects the one-to-one branch explicitly and checks class scores and box distances at every scale using the checkpoint’s 365-class order. The example image checks export parity only. Use the corresponding Objects365v1 annotations for accuracy evaluation.

```bash
python -m samples.vision.ultralytics_yolo.conversion.yolo26.export_objects365_detect \
  --weights yolo26n-objv1-150.pt --opset 11 --image test.jpg --output objv1-detect-n-x5
```

On boards use `--task detect --head objv1` in C++ or `YOLO26DetectConfig(model_path=path, classes_num=365, objects365=True)` in Python. Use a 640 × 640 letterboxed input. Decoding keeps up to 300 cell/class pairs across scales without NMS. Look up class names in the exported manifest’s `labels` array.
