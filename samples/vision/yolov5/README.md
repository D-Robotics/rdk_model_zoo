English | [简体中文](README_cn.md)

# YOLOv5

<a id="overview"></a>
## Algorithm and source

YOLOv5 is a one-stage, anchor-based object detector: a CSPDarknet backbone with FPN+PAN feature fusion feeds detection heads on three feature-map scales (strides 8/16/32), which return COCO-style boxes, scores, and class IDs. The `n/s/m/l/x` scale variants trade speed against accuracy. The source resource is [ultralytics/yolov5](https://github.com/ultralytics/yolov5). X5 and S models use different input tensors and output quantization metadata.

- Python detection defaults to `n-v7.0` on X5 and `x-672` on S100/S600. Choose an explicit converted variant on S100P.
- `s-v2.0-native-20261102` and `n-v7.0-native-20261102` have distinct manifest entries and filenames. Both use nearest-neighbor stretch to 640×640 and three NHWC float32 heads.
- On S boards, use Python for the converted models. It reads float32 logits directly. The C++ detector expects 672×672 inputs and S32 outputs.

YOLOv5 v7.0 instance segmentation (n/s/m/l/x) adds a prototype mask branch to the anchor-based detector and returns one binary mask per instance. Both Python and C++ support the 640×640 segmentation protocol on the four target boards with published or locally compiled models based on the official [v7.0 release](https://github.com/ultralytics/yolov5/releases/tag/v7.0).

<a id="directory"></a>
## Directory structure

```text
yolov5/
├── conversion/                   # Export, calibration and compilation
│   ├── export_v7_seg.py          # Pinned v7.0 segmentation ONNX export
│   ├── compile_v7_seg.py         # Four-target segmentation compilation
│   ├── recipes/                 # Detection compilation recipes
│   ├── licenses/                # Upstream license
│   ├── UPSTREAM_NOTICE.md
│   └── README.md / README_cn.md
├── evaluator/                    # Detection parity and COCO segmentation AP
│   ├── eval_v7_seg.py
│   ├── native/
│   └── README.md / README_cn.md
├── model/                        # Download or manually place artifacts
│   ├── download.py / download.sh / download_model.sh
│   └── README.md / README_cn.md
├── runtime/
│   ├── python/
│   │   ├── main.py / cli.py / run.sh
│   │   ├── detection.py / segmentation.py / spec.py
│   │   └── README.md / README_cn.md
│   └── cpp/
│       ├── inc/ / src/           # Detection and segmentation model classes
│       ├── CMakeLists.txt / launcher.py / run.sh
│       └── README.md / README_cn.md
├── test_data/                    # JPEG examples, COCO labels and reference images
│   └── README.md / README_cn.md
├── tests/                        # Python contracts and C++ host tests
│   ├── cpp/
│   ├── test_v7_seg.py
│   ├── test_v7_conversion.py / test_v7_evaluator.py
│   └── test_readme_contract.py
└── README.md / README_cn.md
```

<a id="support-matrix"></a>
## Supported models and boards

| target | variant(s) | Python | C++ | note |
|---|---|---|---|---|
| X5 | n-v7.0, s/m/l/x-v2.0, s/m/l/x-v7.0 | supported | supported | all nine historical Python variants; C++ build/run per `runtime/cpp/` |
| S100 | x-672 | supported | supported | Python uses `kite.jpg`; C++ per `runtime/cpp/` |
| S100 | n-v7.0-native-20261102 / s-v2.0-native-20261102 | 640×640 | — | Split NV12, float32 heads |
| S100P | n-v7.0-native-20261102-s100p-o1-20261103 / s-v2.0-native-20261102-s100p-o1-20261103 | 640×640 | — | Split NV12, float32 heads |
| S600 | x-672 | supported | supported | Python uses `kite.jpg`; C++ per `runtime/cpp/` |
| S600 | n-v7.0-native-20261102 / s-v2.0-native-20261102 | 640×640 | — | Split NV12, float32 heads |

Python and C++ entries use the target-specific artifacts listed above. Prepare the selected variant and its matching board SDK before running; choose `bus.jpg` for X5 and `kite.jpg` for the S100/S600 672×672 model. Dataset scoring follows the [evaluator](evaluator/README.md).

The Python X5 path uses one packed NV12 input and defaults to direct stretch; the S `x-672` Python path uses split Y/UV inputs and defaults to letterbox. The C++ runtime has its own source defaults and remains documented in `runtime/cpp/`.

<a id="segment-support"></a>
### Instance segmentation (v7.0)

| target | variant | Python | C++ | artifact |
|---|---|---|---|---|
| x5 | n-v7.0, s-v7.0, m-v7.0, l-v7.0, x-v7.0 | implemented | implemented | downloadable `.bin` via `model/download.sh --task segment` |
| s100 | n-v7.0, s-v7.0, m-v7.0, l-v7.0, x-v7.0 | implemented | implemented | downloadable `.hbm` via `model/download.sh --task segment` |
| s100p | n-v7.0, s-v7.0, m-v7.0, l-v7.0, x-v7.0 | implemented | implemented | downloadable `.hbm` via `model/download.sh --task segment` |
| s600 | n-v7.0, s-v7.0, m-v7.0, l-v7.0, x-v7.0 | implemented | implemented | downloadable `.hbm` via `model/download.sh --task segment` |

The segmentation implementation uses 640×640 letterbox on every board. The X5 input is packed NV12, and the S-series input uses separate Y and UV planes. Download precompiled v7.0 segmentation binaries via `bash samples/vision/yolov5/model/download.sh --task segment --target <target> --variant <size>-v7.0` (see [Model preparation](model/README.md#segment-preparation)) or build locally via the [conversion guide](conversion/README.md#segment-v7).

<a id="prerequisites"></a>
## Prerequisites

Use Python 3, NumPy, OpenCV and PyYAML. Board inference additionally requires the matching target image and `hbm_runtime`; S tracking/detection CPU post-processing may need SciPy, `lap==0.5.12`, and `cython-bbox==0.1.5`. Conversion needs the matching RDK OpenExplorer environment. Historical artifacts retain unknown publisher SHA-256 values; converted additions record exact digests in the active manifests.

<a id="quickstart"></a>
## Quick start

From the repository root, prepare one published artifact explicitly, then run the Python detector. This example uses X5 `n-v7.0` with its default quick-check image:

```bash
python3 -m samples.vision.yolov5.model.download \
  --target x5 --variant n-v7.0 \
  --output-dir samples/vision/yolov5/model
python3 -m samples.vision.yolov5.runtime.python.main \
  --target x5 --variant n-v7.0
```

The first command writes `samples/vision/yolov5/model/yolov5n_tag_v7.0_detect_640x640_bayese_nv12.bin` and prints an observed digest; publisher SHA-256 is unknown. The second reads `test_data/bus.jpg`, writes `test_data/result_unified.jpg`, prints detection arrays, and exits `0` on success. For S100, replace both target/variant with `--target s100 --variant x-672`; its file is `model/s100/yolov5x_672x672_nv12.hbm` and the default image is `test_data/kite.jpg`.

For detection, `--list-models` prints manifest entries; for segmentation it lists download URLs and paths. `--dry-run` requires an explicit target and reports the target protocol without loading SDK or model data. Runtime and `run.sh` never download or install anything.

<a id="segment-quickstart"></a>
## Instance segmentation quick start

From the repository root, download and verify the X5 n model, then run inference on the board. For local builds see [conversion](conversion/README.md#segment-v7) and [model preparation](model/README.md#segment-preparation).

```bash
target=x5
size=n
bash samples/vision/yolov5/model/download.sh --task segment --target "$target" --variant "${size}-v7.0"
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target "$target" --variant "${size}-v7.0" --test-img samples/vision/yolov5/test_data/bus.jpg --img-save-path samples/vision/yolov5/test_data/result_seg_python.jpg
```

```bash
# C++ on the matching board
cmake -S samples/vision/yolov5/runtime/cpp -B "samples/vision/yolov5/runtime/cpp/build/$target" -DYOLOV5_TARGET="$target"
cmake --build "samples/vision/yolov5/runtime/cpp/build/$target" --parallel
bash samples/vision/yolov5/runtime/cpp/run.sh --task segment --target "$target" --variant "${size}-v7.0" --test-img samples/vision/yolov5/test_data/bus.jpg --label-file samples/vision/yolov5/test_data/coco_classes.names --output samples/vision/yolov5/test_data/result_seg_cpp.jpg
```

For S100, S100P and S600 set `target` to `s100`, `s100p` or `s600`. For s/m/l/x weights set `size` to the corresponding letter. The same Python command and C++ build/launch commands work on the corresponding board. To inspect all four target plans without hardware or model files, run:

```bash
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target x5 --variant n-v7.0 --dry-run
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target s100 --variant n-v7.0 --dry-run
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target s100p --variant n-v7.0 --dry-run
bash samples/vision/yolov5/runtime/python/run.sh --task segment --target s600 --variant n-v7.0 --dry-run
```

Both runtime commands exit 0 on success. The explicit output paths contain the overlaid masks and bounding boxes. Use `--no-save` to skip image output.

<a id="expected-results"></a>
## Expected results

A successful Python detection run returns JSON arrays `boxes`, `scores`, and `class_ids`, then a saved annotated image. Boxes are original-image XYXY coordinates, scores are `[0,1]`, and class IDs are COCO indices. X5 boxes are integer-truncated after inverse resize; S boxes retain subpixel float coordinates. Empty detections use shapes `(0,4)`, `(0,)`, and `(0,)`. The number of detections depends on the selected model and input image.

Segmentation returns original-image XYXY boxes, confidences, contiguous COCO class IDs (0–79), and one binary ROI mask per retained box. Python CLI prints `mask_shapes` and `mask_pixels` alongside the detection arrays; the two runtime examples save overlays to `test_data/result_seg_python.jpg` and `test_data/result_seg_cpp.jpg`. The number of instances varies by input and weights; the default maximum is 100.

<a id="entry-points"></a>
## Entry points

- [`model/README.md`](./model/README.md): published detection and segmentation paths and checksums.
- [`runtime/python/README.md`](./runtime/python/README.md): parser, stages, target-specific tensor contracts, and API example.
- [`runtime/cpp/README.md`](./runtime/cpp/README.md): C++ detection and segmentation build and run contract.
- [`conversion/README.md`](./conversion/README.md): X5 YAML configurations and export/compile commands.
- [`evaluator/README.md`](./evaluator/README.md): detection parity and COCO instance segmentation box/mask AP.
- [`test_data/README.md`](./test_data/README.md): bundled images, label provenance and offline examples.

<a id="historical-performance"></a>
## Reference performance

See the [evaluator results](evaluator/README.md#reference-results) for X5 BPU throughput, Python postprocessing time and COCO accuracy by variant.

<a id="license"></a>
## License

Repository helper code and source sample documentation follow Apache-2.0. The v7.0 upstream source is GPL-3.0; see [upstream notice](conversion/UPSTREAM_NOTICE.md) and [license](conversion/licenses/YOLOv5-GPL-3.0.txt). The upstream YOLOv5 project and any downloaded weights retain their own license and provenance; historical entries with `sha256: null (unknown)` are not authenticated publisher digests. Converted additions retain their exact hashes and upstream model licenses.

<a id="converted-s-artifacts"></a>
## 640×640 detection artifacts for S100 and S600

| Target | Variant | Artifact | Runtime |
|---|---|---|---|
| S100 | `n-v7.0-native-20261102` | `s100/yolov5n_tag_v7.0_native_640x640_nashe_nv12_20261102.hbm` | Python |
| S600 | `n-v7.0-native-20261102` | `s600/yolov5n_tag_v7.0_native_640x640_nashp_nv12_20261102.hbm` | Python |
| S100 | `s-v2.0-native-20261102` | `s100/yolov5s_tag_v2.0_native_640x640_nashe_nv12_20261102.hbm` | Python |
| S600 | `s-v2.0-native-20261102` | `s600/yolov5s_tag_v2.0_native_640x640_nashp_nv12_20261102.hbm` | Python |

```bash
python3 -m samples.vision.yolov5.model.download --target s100 --variant n-v7.0-native-20261102
python3 -m samples.vision.yolov5.runtime.python.main --target s100 --variant n-v7.0-native-20261102 --dry-run
```

These 640×640 profiles use split UINT8 Y/UV inputs and three NHWC float32 raw heads. Use Python for these profiles. The S-series C++ detector expects 672×672 inputs. Exact URLs, SHA-256 and model license are in `docs/release/s/models.yaml` and the public release manifest.

<a id="converted-s-profiles"></a>
## S100P detection profiles

For S100P, choose the target-specific variant and file shown in [model preparation](model/README.md#converted-s-profiles).
