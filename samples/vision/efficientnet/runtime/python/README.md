English | [简体中文](README_cn.md)

# EfficientNet Python runtime

<a id="overview"></a>
## Python inference

[`main.py`](main.py) parses arguments, constructs `EfficientNetClassifier`, calls `predict`, and displays results.
[`classify.py`](classify.py) contains model initialization, preprocessing, inference, and postprocessing.
[`cli.py`](cli.py) groups command options, published model selection, and result presentation.
Image reading, label validation, and SDK sessions use `utils/py_utils/`.

<a id="directory"></a>
## Directory structure

```text
python/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── classify.py  # Classification preprocessing, inference, and postprocessing
├── cli.py  # Arguments and result presentation
├── main.py  # Command-line entry
└── run.sh  # Run the sample
```

<a id="environment"></a>
## Environment

For inference use the board image’s Python environment and `hbm_runtime`. Install NumPy, OpenCV, PyYAML and Pillow from the repository root.

```bash
python3 -m pip install -r samples/vision/efficientnet/requirements-host.txt
```

<a id="usage"></a>
## Usage

Run from the repository root. On a host, use `--help`, `--list-models` or `--dry-run` to inspect the model selection without the board SDK.

```bash
python3 samples/vision/efficientnet/runtime/python/main.py --list-models --target auto
python3 samples/vision/efficientnet/runtime/python/main.py --target x5 --variant timm-b2-ra-in1k --dry-run
```

X5 defaults to `b2`. S100 and S600 default to `lite0`. On S100P, specify a `timm-` variant with `--variant`.

On X5, [prepare the model](../../model/README.md#preparation) and run the default example. The second inference command shows the equivalent explicit options.

```bash
bash samples/vision/efficientnet/model/download.sh x5 b2
python3 samples/vision/efficientnet/runtime/python/main.py

python3 samples/vision/efficientnet/runtime/python/main.py \
  --target x5 \
  --asset-id x5:efficientnet:EfficientNet_B2_224x224_nv12.bin \
  --model-path samples/vision/efficientnet/model/EfficientNet_B2_224x224_nv12.bin \
  --test-img samples/vision/efficientnet/test_data/Scottish_deerhound.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

For S100, use the same variant for download and inference. The local `run.sh` forwards these options to `main.py`.

```bash
python3 samples/vision/efficientnet/model/download.py --target s100 --variant timm-b2-ra-in1k-s-int16-o1-20261103
python3 samples/vision/efficientnet/runtime/python/main.py --target s100 --variant timm-b2-ra-in1k-s-int16-o1-20261103 \
  --test-img samples/vision/efficientnet/test_data/Scottish_deerhound.JPEG --top-k 3
```

For Lite1, the S100 input is 240×240.

```bash
bash samples/vision/efficientnet/model/download.sh s100 lite1
python3 samples/vision/efficientnet/runtime/python/main.py --target s100 --variant lite1
```

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | choice | auto | execution target: `auto`, `x5`, `s100`, `s100p`, `s600`; an execution target must match detected hardware |
| `--asset-id` | string | null | complete `group:sample:filename` reference from the manifest |
| `--variant` | choice | null | X5 defaults to `b2`. S100 and S600 default to `lite0`. On S100P, specify a `timm-` variant with `--variant`. |
| `--model-path` | string | null | Local `.bin` or `.hbm` file. Supply `--asset-id` with a custom path. Defaults to the selected file under `model/`. |
| `--test-img` | string | samples/vision/efficientnet/test_data/Scottish_deerhound.JPEG | BGR input image |
| `--label-file` | string | datasets/imagenet/imagenet_classes.names | one-label-per-line ImageNet labels |
| `--top-k` | int | 5 | number of printed results |
| `--topk` | int | 5 | alias of `--top-k` |
| `--resize-type` | int | null | Omit to use the model’s preprocessing. Overrides are `0` for stretch or `1` for letterbox with BGR 127 padding. |
| `--priority` | int | 0 | runtime scheduling priority (0-255) |
| `--bpu-cores` | int list | [0] | runtime BPU core indexes |
| `--img-save-path` | string | null | optional annotated output image path |
| `--list-models` | flag | false | list manifest-backed references without board access |
| `--dry-run` | flag | false | resolve/check a selection without loading a model or SDK |

Defaults above are the values defined in `build_parser` ([cli.py](cli.py)).

<a id="results"></a>
## Results

A successful run exits with code 0 and prints class IDs, scores and labels in descending score order. Set `--img-save-path` to save an annotated image.

- `timm-*` use internal mode 2. Leave `--resize-type` unset so Pillow scales the shorter edge to 256 pixels with bicubic interpolation and takes a centered 224×224 crop with rounded offsets.
- Other variants use letterboxing by default. X5 takes a packed `uint8` NV12 buffer of `H*W*3/2` bytes (75,264 at 224×224).
- S100, S100P and S600 take separate `uint8` planes, Y `(1,H,W,1)` and UV `(1,H/2,W/2,2)`.
- Lite0 uses 224×224 (UV 112×112) and Lite4 uses 380×380 (UV 190×190). Direct stretch uses nearest-neighbor interpolation for Lite and linear interpolation for X5.

After squeezing singleton dimensions, the `raw_f32` logits have shape `(1000,)`. The classifier applies softmax before selecting the Top-K. Integer output requires `dequant` and matching quantization metadata.

<a id="integration-example"></a>
## Integration example

Run `bash samples/vision/efficientnet/model/download.sh s100 lite1` from the repository root. On the matching board, run the example from the same directory.

```python
from samples.vision.efficientnet.runtime.python.classify import EfficientNetClassifier
from samples.vision.efficientnet.runtime.python.cli import default_labels, resolve_selection

selection = resolve_selection(
    "s100",
    asset_id="s:efficientnet:s100/efficientnet_lite1_240x240_nv12.hbm",
    model_path="samples/vision/efficientnet/model/s100/efficientnet_lite1_240x240_nv12.hbm",
)
contract = selection.contract
model = EfficientNetClassifier(
    selection.model_path, target=selection.target,
    input_size=(contract.input_height, contract.input_width),
    class_count=contract.class_count, top_k=5,
    labels=default_labels("datasets/imagenet/imagenet_classes.names"),
    resize_type=contract.resize_type,
    resize_interpolation=contract.resize_interpolation,
    resize_shorter=contract.resize_shorter,
    score_policy=contract.output_score_policy,
    output_transform=contract.output_transform,
)
result = model.predict("samples/vision/efficientnet/test_data/Scottish_deerhound.JPEG")
print(result.class_ids, result.scores, result.labels)
```

`predict` accepts a local image path or BGR `uint8` NumPy array; the input array remains unchanged. The three stages can also be driven explicitly:
`prepared = model.preprocess(source)`, `outputs = model.infer(prepared)`,
`result = model.postprocess(outputs)` — `predict` chains exactly these
steps.

<a id="stage-io"></a>
## Stage I/O

| Stage | Input | Output |
| --- | --- | --- |
| `preprocess` (`pre_process`) | image path or one BGR `uint8` array (any size) | `PreparedInput.tensors` (target-shaped NV12 tensors at the variant geometry) + `PreparedInput.transform` (frozen per-call resize context) |
| `infer` (`forward`) | `PreparedInput` | Raw SDK output dictionary with float32 logits, X5 `[1,1000,1,1]` or S-series `[1,1000]` |
| `postprocess` (`post_process`) | raw outputs (no context: classification consumes no geometry) | `ClassificationResult(class_ids, scores, labels)`, stable descending Top-K under the declared score policy |
| `predict` | image path or BGR `uint8` array | chains the three stages, same `ClassificationResult` |

<a id="troubleshooting"></a>
## Troubleshooting

| Symptom | Check |
| --- | --- |
| `Cannot identify this board` | Select a target supported by the sample and run inference on the matching board. |
| `model_path requires --asset-id` | Pass the exact qualified reference from `--list-models` with `--asset-id`. |
| input shape or dtype mismatch | Confirm the artifact reference and runtime metadata; a lite1 artifact declares 240x240 and rejects 224 metadata rather than resizing in secret. |
| output differs from a reference run | Compare the same artifact, image, resize mode, Top-K, and raw output before changing score semantics. |
