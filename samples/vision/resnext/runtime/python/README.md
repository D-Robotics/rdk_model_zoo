English | [简体中文](README_cn.md)

# ResNeXt Python runtime

<a id="overview"></a>
## Python inference

[`main.py`](main.py) parses arguments, constructs `ResNeXtClassifier`, calls `predict`, and displays results.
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

On the board, use the system Python with `hbm_runtime`, NumPy, OpenCV and PyYAML. For `--list-models` and `--dry-run` on a host, follow the [host setup](../../README.md#prerequisites).

The timm variants also require `Pillow>=9.1` for center cropping.

<a id="usage"></a>
## Usage

Run all commands from the repository root. On a host, list the registered models and inspect the default X5 selection.

```bash
python3 samples/vision/resnext/runtime/python/main.py --list-models
python3 samples/vision/resnext/runtime/python/main.py --dry-run --target x5
```

On X5, download the model and run the example. A successful run prints five predictions and exits with code 0.

```bash
# cwd: repository root
bash samples/vision/resnext/model/download.sh x5 50_32x4d
python3 samples/vision/resnext/runtime/python/main.py \
  --target x5 --variant 50_32x4d \
  --test-img samples/vision/resnext/test_data/bee_eater.JPEG \
  --label-file datasets/imagenet/imagenet_classes.names
```

After download, the zero-argument command detects the board. `run.sh` forwards the same options.

```bash
# cwd: repository root
python3 samples/vision/resnext/runtime/python/main.py
```

For S100, first follow [model preparation](../../model/README.md#preparation), then run the following command on the board.

```bash
python3 samples/vision/resnext/runtime/python/main.py --target s100 --variant timm-50-32x4d-a1h-in1k-s-int16-o1-20261103
```

<a id="parameters"></a>
## Parameters

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `--target` | choice | auto | execution target: `auto`, `x5`, `s100`, `s100p`, `s600`; an execution target must match detected hardware |
| `--asset-id` | string | null | complete `group:sample:filename` reference from the manifest |
| `--variant` | choice | null | X5 default `50_32x4d`. Use `--list-models` for target-specific names. |
| `--model-path` | string | null | Local `.bin` or `.hbm` path. Supply `--asset-id` when overriding the default path. |
| `--test-img` | string | samples/vision/resnext/test_data/bee_eater.JPEG | BGR input image |
| `--label-file` | string | datasets/imagenet/imagenet_classes.names | one-label-per-line ImageNet labels |
| `--top-k` | int | 5 | number of printed results |
| `--topk` | int | 5 | alias of `--top-k` |
| `--resize-type` | int | null | `0` stretches, `1` preserves aspect ratio with padding. Omit to use the model policy. |
| `--priority` | int | 0 | runtime scheduling priority (0-255) |
| `--bpu-cores` | int list | [0] | runtime BPU core indexes |
| `--img-save-path` | string | null | optional annotated output image path |
| `--list-models` | flag | false | list manifest-backed references without board access |
| `--dry-run` | flag | false | resolve/check a selection without loading a model or SDK |

<a id="results"></a>
## Results

`ClassificationResult` contains int64 class IDs, float32 softmax scores and a tuple of labels. The CLI prints the top K in descending score order, breaking ties by ascending class ID. Pass `--img-save-path` to save an annotated image.

<a id="integration-example"></a>
## Integration example

Download the model first, then run this example from the repository root. Labels are optional and omitted here, so their values are class ID strings.

```python
from samples.vision.resnext.runtime.python.classify import ResNeXtClassifier
from samples.vision.resnext.runtime.python.cli import resolve_selection

selection = resolve_selection("x5", variant="50_32x4d")
contract = selection.contract
model = ResNeXtClassifier(
    selection.model_path, target=selection.target,
    input_size=(contract.input_height, contract.input_width),
    class_count=contract.class_count, top_k=5,
    resize_type=contract.resize_type,
    resize_shorter=contract.resize_shorter,
    resize_interpolation=contract.resize_interpolation,
    score_policy=contract.output_score_policy,
    output_transform=contract.output_transform,
)
result = model.predict("samples/vision/resnext/test_data/bee_eater.JPEG")
print(result.class_ids, result.scores, result.labels)
```

`predict` accepts a local image path or BGR `uint8` array; the input array remains unchanged.

<a id="stage-io"></a>
## Stage I/O

| Stage | Input | Output |
| --- | --- | --- |
| `preprocess` | Image path or BGR uint8 H×W×3 | `PreparedInput` with NV12 tensors and resize context |
| `infer` | `PreparedInput` | Raw output tensors by name |
| `postprocess` | float32 logits that squeeze to `(1000,)` | Softmax scores and stable Top-K in `ClassificationResult` |
| `predict` | Image path or BGR array | Result of the three stages |

- X5 uses one packed uint8 NV12 buffer (75264 bytes). The `50_32x4d` variant uses linear letterboxing with BGR 127 padding.
- S-series models take separate uint8 Y `[1,224,224,1]` and UV `[1,112,112,2]` tensors.
- The timm preprocessing policy (mode 2) uses Pillow bicubic interpolation to resize the shorter edge to 256, then crops 224×224 at the rounded center offsets.

<a id="troubleshooting"></a>
## Troubleshooting

- If the file is missing, follow [model preparation](../../model/README.md#preparation) for the selected board. An external path requires its exact `--asset-id`.
- For a shape or dtype mismatch, compare the target, variant and model metadata with the listed input and output tensors.
