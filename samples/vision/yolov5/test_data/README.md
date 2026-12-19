English | [简体中文](README_cn.md)

# YOLOv5 example inputs

<a id="overview"></a>
## Example data and labels

These bundled images enable offline object detection and instance segmentation inference with a prepared model. OpenCV reads JPEG images into uint8 BGR HWC arrays. Python uses `bus.jpg` on X5 and `kite.jpg` on S targets by default; the segmentation C++ launcher uses `bus.jpg` on all four targets.

<a id="directory"></a>
## Directory structure

```text
test_data/
├── bus.jpg       # X5 default photo (810×1080)
├── kite.jpg      # S-series Python default photo (1352×900)
├── coco_classes.names
├── demo_rdkx5_yolov5s_tag2.0_detect.jpg
├── result.jpg
├── yolov5n_tag_v7.0_detect_640x640_bayese_nv12.png
├── yolov5s_tag_v2.0_detect_640x640_bayese_nv12.png
└── README.md / README_cn.md
```

The last four image files are historical detection illustrations, not v7.0 segmentation outputs. They do not have to be supplied to inference.

<a id="source"></a>
## Source and annotation

The two sample photos are byte-identical to the [repository COCO example assets](../../../../datasets/coco/README.md#files). They are existing repository images; their original photo-level source attribution and license are not recorded in the sample. For redistribution that requires verified image rights, use an image you own or have permission to share.

The 80-entry `coco_classes.names` label file uses the standard contiguous COCO model indices 0–79, with one display name per line. Some names use VOC synonyms as described in the repository COCO guide. Visualizations use these display labels. COCO evaluation converts model indices to sparse annotation category IDs and requires the official 5000-image val2017 set and annotations, separately prepared according to the [evaluator](../evaluator/README.md).

<a id="usage"></a>
## Run with the supplied images

Prepare the appropriate local segmentation artifact using [model preparation](../model/README.md#segment-preparation), then run the following from the repository root on X5. Use the corresponding target name and prepared artifact for S100, S100P or S600. `--test-img` can point to another readable BGR photograph.

```bash
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target x5 --variant n-v7.0 --test-img samples/vision/yolov5/test_data/bus.jpg --img-save-path samples/vision/yolov5/test_data/result_seg_python.jpg

cmake -S samples/vision/yolov5/runtime/cpp -B samples/vision/yolov5/runtime/cpp/build/x5 -DYOLOV5_TARGET=x5
cmake --build samples/vision/yolov5/runtime/cpp/build/x5 --parallel
bash samples/vision/yolov5/runtime/cpp/run.sh --task segment --target x5 --variant n-v7.0 --test-img samples/vision/yolov5/test_data/bus.jpg --label-file samples/vision/yolov5/test_data/coco_classes.names --output samples/vision/yolov5/test_data/result_seg_cpp.jpg
```

The Python command reads the bundled image, prints class IDs, confidence, boxes, mask dimensions and foreground pixel counts, and saves the overlay to `test_data/result_seg_python.jpg`. The C++ command saves its output to `test_data/result_seg_cpp.jpg`. Both commands return 0 on success; use `--no-save` to skip saving. These examples are visual smoke checks; dataset AP requires [full evaluation](../evaluator/README.md#command).
