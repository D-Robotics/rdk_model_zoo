English | [简体中文](README_cn.md)

# FasterNet Python runtime

<a id="overview"></a>
## Python inference

[`main.py`](main.py) parses arguments, constructs `FasterNetClassifier`, calls `predict`, and displays results.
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

On X5, S100, S100P or S600, use system Python 3 with the board image’s `hbm_runtime`, NumPy, OpenCV and PyYAML. Install Pillow for `timm-` variants.

For host checks, install the Python dependencies from the repository root. The help, list and dry-run commands work without the board SDK.

```bash
python3 -m pip install -r samples/vision/fasternet/requirements-host.txt
```

<a id="usage"></a>
## Usage

Run from the repository root. List model IDs and preview a selection without downloading any files.

```bash
python3 samples/vision/fasternet/runtime/python/main.py --list-models
python3 samples/vision/fasternet/runtime/python/main.py --dry-run --target x5
```

On X5, download the default `s` model and classify `drake.JPEG`.

```bash
bash samples/vision/fasternet/model/download.sh x5 s
python3 samples/vision/fasternet/runtime/python/main.py
```

On S100, select a variant explicitly and save the annotated image. For S100P or S600, change the target in both commands.

```bash
python3 samples/vision/fasternet/model/download.py --target s100 --variant timm-s-in1k-s-int16-o1-20261103
python3 samples/vision/fasternet/runtime/python/main.py --target s100 --variant timm-s-in1k-s-int16-o1-20261103 \
  --test-img samples/vision/fasternet/test_data/drake.JPEG --img-save-path fasternet-result.jpg
```

`run.sh` forwards the same arguments to `main.py`. A successful run prints the top five predictions by default and exits with code 0.

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | choice | auto | execution target: `auto`, `x5`, `s100`, `s100p`, `s600`; an execution target must match detected hardware |
| `--asset-id` | string | null | complete `group:sample:filename` reference from the manifest |
| `--variant` | choice | null | X5 defaults to `s`. For S-series boards choose a full name from `--list-models`. |
| `--model-path` | string | null | Local `.bin` or `.hbm` path. Supply the matching `--asset-id`. Omit to use the standard download path. |
| `--test-img` | string | samples/vision/fasternet/test_data/drake.JPEG | BGR input image |
| `--label-file` | string | datasets/imagenet/imagenet_classes.names | one-label-per-line ImageNet labels |
| `--top-k` | int | 5 | number of printed results |
| `--topk` | int | 5 | alias of `--top-k` |
| `--resize-type` | int | null | `0` stretches and `1` scales with padding. Omit to use the preprocessing defined for the variant. |
| `--priority` | int | 0 | runtime scheduling priority (0-255) |
| `--bpu-cores` | int list | [0] | runtime BPU core indexes |
| `--img-save-path` | string | null | optional annotated output image path |
| `--list-models` | flag | false | list manifest-backed references without board access |
| `--dry-run` | flag | false | resolve/check a selection without loading a model or SDK |

Defaults above are the values defined in `build_parser` ([cli.py](cli.py)).

<a id="results"></a>
## Results

The CLI prints the class ID, label and softmax score for each rank. Ties favor the lower ID. Only `--img-save-path` writes an annotated image.

`ClassificationResult` contains `class_ids` (int64), `scores` (float32) and `labels` (tuple of strings), each with K entries.

<a id="integration-example"></a>
## Integration example

Prepare the [X5 model](../../model/README.md#preparation) and run this from the repository root on X5. Without a label list, the API returns class IDs as strings in `labels`.

```python
from samples.vision.fasternet.runtime.python.classify import FasterNetClassifier
from samples.vision.fasternet.runtime.python.cli import resolve_selection

selection = resolve_selection(
    "x5",
    asset_id="x5:fasternet:FasterNet_S_224x224_nv12.bin",
    model_path="samples/vision/fasternet/model/FasterNet_S_224x224_nv12.bin",
)
contract = selection.contract
model = FasterNetClassifier(
    selection.model_path, target=selection.target,
    input_size=(contract.input_height, contract.input_width),
    class_count=contract.class_count, top_k=5,
    resize_type=contract.resize_type,
    resize_shorter=contract.resize_shorter,
    resize_interpolation=contract.resize_interpolation,
    score_policy=contract.output_score_policy,
    output_transform=contract.output_transform,
)
source = "samples/vision/fasternet/test_data/drake.JPEG"
result = model.predict(source)
print(result.class_ids, result.scores, result.labels)
```

To inspect intermediate tensors, replace the `predict` call above with these three calls.

```python
prepared = model.preprocess(source)
outputs = model.infer(prepared)
result = model.postprocess(outputs)
```

<a id="stage-io"></a>
## Stage inputs and outputs

| Stage | Input | Output |
| --- | --- | --- |
| `preprocess` | Image path or BGR `uint8` array `(H,W,3)` | `PreparedInput` with NV12 tensors and resize parameters |
| `infer` | `PreparedInput` or its tensor mapping | Raw float32 logits keyed by output name, shape `(1000,)` after squeezing |
| `postprocess` | Raw output mapping | `ClassificationResult` with the top K softmax scores |

- X5 uses one packed `uint8` tensor of 75,264 bytes. S-series models use Y `(1,224,224,1)` and UV `(1,112,112,2)`.
- X5 variants without the `timm-` prefix use linear letterbox resizing with BGR 127 padding.
- For `timm-` variants, omit `--resize-type`. The model selects mode 2 internally. Pillow uses bicubic interpolation to resize the shorter edge to 256 pixels, then crops 224×224 at the rounded center offset.

<a id="troubleshooting"></a>
## Troubleshooting

- If the model is missing, check the path shown by `--dry-run` and [download the matching file](../../model/README.md#preparation).
- If you set `--model-path`, copy the complete `--asset-id` from `--list-models`.
- For a board or tensor mismatch, check the target, file format and NV12 layout against the [support matrix](../../README.md#support-matrix).
