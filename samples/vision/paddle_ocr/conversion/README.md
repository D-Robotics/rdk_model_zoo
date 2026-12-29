English | [简体中文](README_cn.md)

# PaddleOCR model conversion

Convert models on an x86 Linux host in the RDK OpenExplorer (OE) environment for your board. Select a recipe by board and model version.

| Target | Family | Toolchain / march | Committed recipes | Runtime contract they must reproduce |
| --- | --- | --- | --- | --- |
| X5 | PP-OCRv3 English | `hb_mapper`, `bayes-e` (OE X5 v1.2.8) | `x5/ptq_yamls/*.yaml` | packed NV12 detector input; `[1,40,97,1]` recognizer output |
| S100 | PP-OCRv6 | `hb_compile`, `nash-e` (S OpenExplore) | `s100/*_configs.yaml` | split NV12 detector input; `[1,40,18710]` F32 recognizer output; trailing `Dequantize` on the detector |
| S100 / S100P / S600 | PP-OCRv3 English | `hb_compile`, `nash-e` / `nash-m` / `nash-p` | `recipes/ppocrv3-en-*-r02.yaml` | BGR F32 NCHW input, `[1,40,97]` recognizer output |

<a id="source-model"></a>
## Source model

Obtain matching detector and recognizer models from [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR).

- For X5 PP-OCRv3, use the English `en_PP-OCRv3_det_infer` and `en_PP-OCRv3_rec_infer` ONNX files.
- For S-series PP-OCRv3, extract `en_PP-OCRv3_det_infer.tar` and `en_PP-OCRv3_rec_infer.tar`. The [export script](export_v3.py) checks separate SHA-256 digests for the model program and parameters.
- PP-OCRv3 preprocessing and vocabulary follow this [upstream revision](https://github.com/PaddlePaddle/PaddleOCR/tree/c833dfc9ff04a4bce5749b808c200688b4f7bd3a). Its 96 English alphabet entries include two spaces. The blank brings the class count to 97.
- Export S100 PP-OCRv6 with Paddle2ONNX opset 19. Its [dictionary](../test_data/s100/ppocrv6_dict.txt), blank and trailing space yield 18,710 classes.

<a id="directory"></a>
## Directory structure

```text
conversion/
├── export_v3.py
├── prepare_v3_calibration.py
├── recipes/
├── converted_targets_20261104.json
├── s100/  # Files for s100
├── scripts/  # Files for scripts
├── x5/  # Files for x5
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="toolchain-targets"></a>
## Toolchain and targets

For S-series PP-OCRv3, use the S SDK 3.7.0 CPU image with `hb_compile` 3.5.3, HMCT 2.6.5 and HBDK 4.7.5.

X5 (OE X5 v1.2.8) — download, load, and start the official image:

```bash
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
docker load -i docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
docker run -it --rm -v /path/to/rdk_model_zoo:/data openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 /bin/bash
```

Or download the offline Docker image from the [D-Robotics Developer Community](https://forum.d-robotics.cc/t/topic/35229).

Set `OE_IMAGE` to the local S-series OE image name.

S (OpenExplore) — start the matching S-series OE container, then work from
`/workspace`:

```bash
sudo docker run -it --rm --network host --shm-size=15g \
  -v "$(pwd)":/workspace --workdir /workspace \
  "$OE_IMAGE" /bin/bash
```

OE resource entry point: <https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview>.
OE toolchain online manual: <https://toolchain.d-robotics.cc/>.

`hb_mapper`, `hb_compile`, and `hrt_model_exec` are supplied by those
environments. The S100 PP-OCRv6 recipes use `nash-e`; switch the `march`
field to `nash-m` (S100P) or `nash-p` (S600) to compile for the other
S-series SoCs — the output prefixes stay unchanged.

<a id="export"></a>
## Export

### S-series PP-OCRv3

Run from the repository root with PaddlePaddle, Paddle2ONNX, ONNX, ONNX Runtime, NumPy and OpenCV installed. Substitute the model directory and at least three real images. Choose a new output directory.

The export script compares all Paddle Inference and ONNX outputs on CPU using the supplied images and a deterministic random input, with `atol=1e-4` and `rtol=1e-3`.

```bash
paddle2onnx --model_dir /path/to/en_PP-OCRv3_det_infer \
  --model_filename inference.pdmodel --params_filename inference.pdiparams \
  --save_file /path/to/raw-det.onnx --opset_version 11
python3 -m samples.vision.paddle_ocr.conversion.export_v3 \
  --role det --model-dir /path/to/en_PP-OCRv3_det_infer \
  --raw-onnx /path/to/raw-det.onnx --image /path/to/real1.jpg \
  --image /path/to/real2.jpg --image /path/to/real3.jpg \
  --output /path/to/fresh/det-export
```

For the recognizer, replace `det` with `rec` throughout, use its model directory and supply real word crops. Each output directory contains `model.onnx` and `source-parity.json`.

### S100 PP-OCRv6

S100 PP-OCRv6 ONNX export (upstream PaddlePaddle; network access to clone
and install happens here, on the host, before any OE step):

```bash
git clone https://github.com/PaddlePaddle/PaddleOCR.git
cd PaddleOCR
python3 -m pip install -e .
python3 -m pip install paddle2onnx onnxruntime

# outputs: det_onnx/model_detv6.onnx and rec_onnx/model_recv6.onnx
paddle2onnx --model_dir ./inference/PP-OCRv6_det_infer \
  --model_filename inference.pdmodel \
  --params_filename inference.pdiparams \
  --save_file ./inference/det_onnx/model_detv6.onnx \
  --opset_version 19 \
  --enable_onnx_checker True

paddle2onnx --model_dir ./inference/PP-OCRv6_rec_infer \
  --model_filename inference.pdmodel \
  --params_filename inference.pdiparams \
  --save_file ./inference/rec_onnx/model_recv6.onnx \
  --opset_version 19 \
  --enable_onnx_checker True
```

Copy the results to the paths the S100 YAMLs expect (or edit only the
documented `onnx_model` field): `conversion/onnx/model_detv6.onnx` and
`conversion/onnx/model_recv6.onnx`.

### X5 PP-OCRv3

Place the upstream `en_PP-OCRv3_det_infer.onnx` and `en_PP-OCRv3_rec_infer.onnx` files under `conversion/x5/`.

<a id="calibration"></a>
## Calibration

### S-series PP-OCRv3

From the repository root, sample 100 distinct CTW1500 training images for detection and annotated word crops for recognition. The script uses seed 42. Repeat with `--role rec` and separate input and output directories for the recognizer.

```bash
python3 -m samples.vision.paddle_ocr.conversion.prepare_v3_calibration \
  --role det --images /path/to/real-det-images \
  --output /path/to/fresh/det-calibration --count 100
```

Calibration and inference share [BGR preprocessing](../runtime/python/preprocess_v3.py). Each model takes one normalized F32 NCHW `featuremap` tensor.

- Detection uses bilinear resizing to 640×640, division by 255 and ImageNet mean/std normalization. Output shape is `[1,1,640,640]`.
- Recognition preserves aspect ratio up to height 48 and width 320, applies `(pixel/255-0.5)/0.5` and pads with zeros on the right. Output shape is `[1,40,97]`.

### X5 PP-OCRv3 and S100 PP-OCRv6

A suitable calibration corpus for the recognizers is the
[ICDAR2019-LSVT dataset](https://ai.baidu.com/broad/introduction?dataset=lsvt)
(450,000 Chinese street-view images: 50,000 fully annotated with bbox +
text, 400,000 weakly annotated with text only;
[download](https://ai.baidu.com/broad/download?dataset=lsvt)). Any
representative image set from the deployment domain works.

The checked-in helper turns a directory of BGR images into the input
tensors the committed recipes expect (no conversion, no network). Run from
`samples/vision/paddle_ocr/conversion`:

```bash
# X5 hb_mapper: two separate empty directories so detector and recognizer
# tensors cannot mix; point the det/rec YAML cal_data_dir at them first.
python3 scripts/prepare_calibration.py \
  --images /data/calibration/images --output ./x5/calibration_data_detector \
  --target x5 --stage detector
python3 scripts/prepare_calibration.py \
  --images /data/recognition/crops --output ./x5/calibration_data_recognizer \
  --target x5 --stage recognizer

# S100 hb_compile: these outputs are the ../calibration_data and
# ../calibration_data_rec_new/cropped_images_npy values in the committed YAMLs.
python3 scripts/prepare_calibration.py \
  --images /data/calibration/images --output ./calibration_data \
  --target s100 --stage detector
python3 scripts/prepare_calibration.py \
  --images /data/recognition/crops \
  --output ./calibration_data_rec_new/cropped_images_npy \
  --target s100 --stage recognizer
```

Detector tensors are resized to 640×640 RGB float32; recognizer tensors to
320×48 RGB float32 in `[0,1]`, matching the runtime's `no_preprocess`
input. The X5 output extension is `.rgbchw`, the S100 extension `.npy`.
Use separate empty output directories for each stage and choose images and crops representative of your deployment.

<a id="compile"></a>
## Compile

### S-series PP-OCRv3

Use a separate working directory for each board and stage. Place the exported `model.onnx`, its `calibration/` directory and matching YAML from [recipes](recipes/) there. In the S100 detector directory, run the following command.

```bash
hb_compile -c ppocrv3-en-det-s100-r02.yaml
```

Use the `rec` recipe for recognition and select the `s100`, `s100p` or `s600` filename for the target. Recipes specify INT16 PTQ, `max_percentile: 0.9999`, O1, one core and two compiler jobs. Look for `output/*.hbm`.

### X5 PP-OCRv3 and S100 PP-OCRv6

X5 PP-OCRv3, inside the OE X5 v1.2.8 environment from `conversion/x5`
after placing the two ONNX files and calibration directories there
(outputs: `model_output/*.bin`; success: `hb_mapper` exits 0):

```bash
hb_mapper checker --model-type onnx --march bayes-e \
  --model ./en_PP-OCRv3_det_infer.onnx
hb_mapper checker --model-type onnx --march bayes-e \
  --model ./en_PP-OCRv3_rec_infer.onnx

hb_mapper makertbin --model-type onnx \
  --config ptq_yamls/paddleocr_det_config.yaml
hb_mapper makertbin --model-type onnx \
  --config ptq_yamls/paddleocr_rec_config.yaml
```

Emitted filenames:

```text
model_output/en_PP-OCRv3_det_infer-deploy_640x640_nv12.bin
model_output/en_PP-OCRv3_rec_infer-deploy_48x320_rgb.bin
```

The detector YAML retains the observed RGB mean/scales, `nv12` runtime
input, `bayes-e`, and O3 compiler level; the recognizer YAML retains
`featuremap` NCHW/no-preprocess and the three observed `p2o.Softmax.*`
int16 node mappings.

S100 PP-OCRv6, inside the S OpenExplore environment from
`conversion/s100` (outputs: `model_output/*.hbm`; success: `hb_compile`
exits 0):

```bash
hb_compile -c paddleocr_det_configs.yaml
hb_compile -c paddleocr_rec_configs.yaml
```

Emitted filenames:

```text
model_output/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm
model_output/PP-OCRv6_rec_infer-deploy_48x320_rgb.hbm
```

The detector recipe keeps the trailing `Dequantize` node — do **not** set
`remove_node_type: "Dequantize"`: the runtime reads `fetch_name_0` as an
F32 probability map and thresholds it directly, so removing the node
changes the contract. The recognizer keeps the three `p2o.Softmax.*`
int16 node mappings and `set_all_nodes_int16`; its class count must stay
aligned with the checked-in dictionary plus blank and trailing space.

To compile the S recipes for the other S-series SoCs, switch `march` in
the YAMLs:

| Target platform | `march` | Output prefix unchanged |
| --- | --- | --- |
| RDK S100 | `nash-e` | `PP-OCRv6_*-deploy_*` |
| RDK S100P | `nash-m` | `PP-OCRv6_*-deploy_*` |
| RDK S600 | `nash-p` | `PP-OCRv6_*-deploy_*` |

See [reference results](../evaluator/README.md#reference-results) for performance commands.

<a id="validation"></a>
## Validation

Inspect each generated model before deploying it.

```bash
hrt_model_exec model_info --model_file \
  model_output/en_PP-OCRv3_det_infer-deploy_640x640_nv12.bin
hrt_model_exec model_info --model_file \
  model_output/PP-OCRv6_det_infer-deploy_640x640_nv12.hbm
```

Compare tensor names, shapes, dtypes, and output names with the selected
pair's contract (see [stage I/O](../runtime/python/README.md#stage-io));
register only an artifact whose exact qualified reference and metadata
match. Then confirm on the matching board with the runtime and
the bundled fixture.

<a id="artifacts"></a>
## Artifacts

| Stage | Artifact to retain |
| --- | --- |
| export | the two `.onnx` files, exporter command/version (S100), upstream release identity (X5) |
| calibration | the calibration directories, their image source, and the helper invocation |
| checker | `hb_mapper checker` command and log |
| compile | the YAML used, OE version/image tag, `model_output/` listing |
| deployment | BIN and HBM outputs listed under [compile](#compile) |
| validation | `hrt_model_exec model_info` output, board run command, predictions |

<a id="known-gaps"></a>
## Additional preparation

- Obtain the X5 ONNX files from the upstream release and select the `march` for the target board.
- Prepare representative images and text crops. See the [S-series PP-OCRv3 model details](converted_targets_20261104.json) for model names, inputs, outputs and digests.
