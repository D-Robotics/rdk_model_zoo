English | [简体中文](README_cn.md)

# ViT Python runtime

<a id="overview"></a>
## Python inference

[`main.py`](main.py) runs the CIFAR-10 `ViTClassifier` in [`classify.py`](classify.py). [`cli.py`](cli.py) handles model selection and result display. [`imagenet.py`](imagenet.py) runs ViT-B/16 with its own preprocessing and ImageNet-1k labels.

<a id="directory"></a>
## Directory structure

```text
python/
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── classify.py  # Classification preprocessing, inference, and postprocessing
├── cli.py  # Arguments and result presentation
├── imagenet.py  # ViT-B/16 featuremap inference
├── main.py  # Command-line entry
└── run.sh  # Run the sample
```

<a id="environment"></a>
## Environment

Use a full checkout. S100 inference requires the board-provided `hbm_runtime`; use an S100 board image with its matching SDK and Python environment. Allow disk space for the checkout, selected HBM and outputs. OE is only needed for conversion.

```bash
# cwd: repository root
python3 -m venv .venv-vit
source .venv-vit/bin/activate
python3 -m pip install -r samples/vision/vit/requirements-host.txt
```

For ViT-B/16, install Pillow in the Python environment that runs `imagenet.py`.

```bash
python3 -m pip install "Pillow>=9.1"
```

<a id="usage"></a>
## Usage

### CIFAR-10

From the repository root on S100, prepare INT8 and run either command. `run.sh` also accepts `int8` or `int16` as its first argument.

```bash
bash samples/vision/vit/model/download.sh s100 int8
python3 samples/vision/vit/runtime/python/main.py
python3 samples/vision/vit/runtime/python/main.py --target s100 --variant int8 --test-img samples/vision/vit/test_data/airplane_0000.png --label-file samples/vision/vit/test_data/cifar10_classes.names --top-k 5
```

Inspect the command:

```bash
python3 samples/vision/vit/runtime/python/main.py --list-models
python3 samples/vision/vit/runtime/python/main.py --dry-run --target s100 --variant int16
```

### ViT-B/16 · ImageNet-1k

Use these commands from the repository root. `main.py --list-models` only lists CIFAR-10 models.

```bash
python3 -m utils.py_utils.converted_featuremap --sample vit --target s100 \
  --variant tv-b16-imagenet1k-224-featuremap-int16-cpuptq-o1-20261105 \
  --asset-id s:vit:s100/vit_tv_b16_imagenet1k_224_featuremap_int16_cpuptq_o1_20261105_nashe.hbm
python3 -m samples.vision.vit.runtime.python.imagenet --target s100 \
  --test-img samples/vision/vit/test_data/banner_input_red_panda_20261105.png
```

<a id="parameters"></a>
## Parameters

The table covers `main.py` for CIFAR-10.

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `--target` | choice | auto | auto/x5/s100/s100p/s600; only s100 has assets |
| `--asset-id` | str | None | exact manifest reference |
| `--variant / --model-variant` | choice | None | int8/int16; resolved default int8 |
| `--model-path` | str | None | override requires asset-id |
| `--test-img` | str | samples/vision/vit/test_data/airplane_0000.png | BGR image |
| `--label-file` | str | samples/vision/vit/test_data/cifar10_classes.names | dictionary or one label per line |
| `--top-k / --topk` | int | 5 | 1..10 |
| `--resize-type` | choice | None | 0 direct nearest (published model default); 1 linear letterbox |
| `--priority` | int | 0 | 0..255 |
| `--bpu-cores` | int list | [0] | board core indexes |
| `--img-save-path` | str | None | optional annotated image |
| `--list-models` | flag | false | lists manifest references without executing the model |
| `--dry-run` | flag | false | selection only; no inference |

Image/label defaults resolve to absolute paths inside the checkout. `None` for variant/resize selects the default of the chosen model configuration. List/dry-run are mutually exclusive.

For `imagenet.py`, `--test-img` is required. Defaults are `--target s100`, `--backend board`, `--top-k 5` (range 1–1000) and the [registered ViT-B/16 variant](../../model/README.md#artifacts).

Use `--dry-run` to inspect the selection. For a host comparison, set `--backend source-onnx --source-onnx /path/to/model.onnx` and use the registered ONNX file with ONNX Runtime.

<a id="results"></a>
## Results

- CIFAR-10 prints `ClassificationResult` IDs (0–9), softmax scores and labels. Use `--img-save-path` to save an annotated copy.
- ViT-B/16 prints JSON with `backend`, `target`, `asset_id` and `topk`. Each prediction has `class_id`, `label` and `probability`.

<a id="integration-example"></a>
## Integration example

Download the int8 model on S100 before running this example.

```python
# cwd: repository root on S100; prepare int8 first
from pathlib import Path
from samples.vision.vit.runtime.python.classify import ViTClassifier
from samples.vision.vit.runtime.python.cli import resolve_selection
from utils.py_utils.labels import load_labels

selection = resolve_selection("s100", variant="int8")
labels = load_labels(Path("samples/vision/vit/test_data/cifar10_classes.names"))
contract = selection.contract
model = ViTClassifier(
    selection.model_path, target=selection.target,
    input_size=(contract.input_height, contract.input_width),
    class_count=contract.class_count, top_k=5, labels=labels,
    resize_type=contract.resize_type,
    resize_interpolation=contract.resize_interpolation,
    score_policy=contract.output_score_policy,
    output_transform=contract.output_transform,
)
model.set_scheduling_params(priority=0, bpu_cores=[0])
result = model.predict("samples/vision/vit/test_data/airplane_0000.png")
print(result.class_ids, result.scores, result.labels)
```

`predict` accepts a local image path or a BGR `uint8` array. The stages
can also be driven explicitly (`preprocess`/`infer`/`postprocess`).

<a id="stage-io"></a>
## Stage I/O

`ViTClassifier.predict` runs the following stages for CIFAR-10.

- `preprocess` reads a path or BGR uint8 array. Mode 0 uses nearest-neighbor resize. Mode 1 uses linear interpolation and pads with 127.
- `infer` passes uint8 Y `[1,224,224,1]` and UV `[1,112,112,2]` to the runner and returns the raw output mapping.
- `postprocess` applies softmax to ten float32 logits and selects the Top-K classes. Quantized outputs require `output_transform="dequant"` and SDK quantization metadata.

`imagenet.py` resizes the shorter side to 256 using Pillow bilinear interpolation, center-crops 224×224 and normalizes RGB. The model takes float32 `images [1,3,224,224]` and returns float32 `logits [1,1000]` for softmax ranking.

<a id="troubleshooting"></a>
## Troubleshooting

- If the HBM is missing, use the downloader for your dataset. Pair an external `--model-path` with the exact `--asset-id`.
- Check that the board is S100 and the entry matches the input format and class count. For CIFAR-10 use `--top-k` between 1 and 10.
