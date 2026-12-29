English | [简体中文](README_cn.md)

# YOLO26 ReID conversion

<a id="source-model"></a>
## Source model

Use the [Ultralytics](https://github.com/ultralytics/ultralytics) source that provides `ReidModel`. Obtain the weights and their published SHA-256 from your model provider. See the [AGPL-3.0 notice](UPSTREAM_NOTICE.md).

| Weights | Source file | Requirements |
| --- | --- | --- |
| MSMT17 | `yolo26{n,s,m,l,x}-reid.onnx` | Static FP32 NCHW RGB graph with one 512-element output from `BatchNormalization` followed by `Div` |
| Market-1501 | `yolo26{n,s,m,l,x}-reid-market.pt` | Ultralytics `YOLO` loads a `ReidModel` with `embed_dim == 512`, `train_args.imgsz == 448` and Market-1501 training data |

The exporter fixes the input to `[1, 3, 448, 448]` and takes the feature before the final `Div`. The runtime applies L2 normalization after inference.

<a id="directory"></a>
## Directory structure

```text
conversion/
├── export.py                 # Export the ONNX compiler input
├── prepare_calibration.py    # Prepare Market-1501 crops for both toolchains
├── ptq_yamls/
│   ├── x5/                   # 10 X5 recipes
│   └── s/                    # 30 S100, S100P and S600 recipes
├── UPSTREAM_NOTICE.md
└── licenses/
```

<a id="toolchain-targets"></a>
## Toolchains and targets

| Target | march | OE | Input | Compiler | `optimize_level` |
| --- | --- | --- | --- | --- | --- |
| `x5` | bayes-e | v1.2.8 | `./onnx/<name>_op11.onnx` | `hb_mapper makertbin` | `O3` |
| `s100` | nash-e | v3.7.0 | `./onnx/<name>_op17.onnx` | `hb_compile` | `O2` |
| `s100p` | nash-m | v3.7.0 | `./onnx/<name>_op17.onnx` | `hb_compile` | `O2` |
| `s600` | nash-p | v3.7.0 | `./onnx/<name>_op17.onnx` | `hb_compile` | `O2` |

- **X5** `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8-py310` uses `./calibration/x5` and `optimization: set_Softmax_input_int8,set_Softmax_output_int8`.
- **S** `ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0` uses `./calibration/s` with `input_no_padding` and `output_no_padding` set to `true` under `extra_params`.

<a id="export"></a>
## Export

Install torch, a ReID-enabled ultralytics package, onnx, onnxruntime, onnxslim, NumPy and OpenCV in the export environment. Start in `samples/vision/yolo26_reid/conversion`.

Place `yolo26n-reid.onnx` in `WEIGHTS_DIR` (default `$HOME/yolo26_reid_work/weights`). Set `SHA256` to its release digest and use fresh output paths.

```bash
SRC="$PWD"
WORK_DIR="${WORK_DIR:-$HOME/yolo26_reid_work}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$WORK_DIR/weights}"
mkdir -p "$WORK_DIR/onnx"
cd "$WORK_DIR"
for op in 11 17; do
  python3 "$SRC/export.py" --weights "$WEIGHTS_DIR/yolo26n-reid.onnx" --sha256 "$SHA256" --opset "$op" --output "onnx/yolo26n-reid_op${op}.onnx"
done
```

For Market-1501, update `SHA256` to the digest of the `.pt` file first. Replace `n` in both filenames for other sizes. The exporter also saves `<output-stem>.normalized.onnx` as an opset 17 reference.

```bash
for op in 11 17; do
  python3 "$SRC/export.py" --weights "$WEIGHTS_DIR/yolo26n-reid-market.pt" --sha256 "$SHA256" --opset "$op" --output "onnx/yolo26n-reid-market_op${op}.onnx"
done
```

- **X5** Convert to opset 11 with `ir_version=7`.
- **S** Keep opset 17 or convert opset 20 to 17 with `ir_version=8`.

`export.py` checks the file extensions and input SHA-256 before loading. It compares the normalized features on three seeded inputs (`atol=2e-4`, `rtol=1e-4`) and records output digests in `onnx/manifest.json`.

<a id="calibration"></a>
## Calibration

In `$WORK_DIR`, select 32 unique training JPEGs (the default `--count`) from [Market-1501](../evaluator/README.md#dataset). Use new `selected` and `calibration` directories.

```bash
D="${MARKET1501_ROOT:?Set MARKET1501_ROOT to Market-1501-v15.09.15}"
mkdir selected || exit 1
count=0
for f in "$D"/bounding_box_train/*.jpg; do
  cp "$f" selected/ || exit 1
  count=$((count + 1))
  [ "$count" -eq 32 ] && break
done
test "$count" -eq 32 || exit 1
python3 "$SRC/prepare_calibration.py" --source selected --validation "$D" --output calibration --count 32
```

For the complete archive, the script checks calibration hashes against 23,100 JPEGs, including all 3,368 queries and 19,732 gallery images with distractors. This check keeps all 19,281 evaluation images out of calibration.

| Output | Contents |
| --- | --- |
| `calibration/x5/` | Headerless float32 NCHW RGB `.bin` files in [0, 255] |
| `calibration/s/` | float32 NCHW RGB `.npy` tensors divided by 255 |
| `calibration/manifest.json` | Calibration hashes, validation count and overlap count |

### Quantization settings

- `input_type_rt: nv12`, `input_type_train: rgb`, `input_layout_train: NCHW`
- `norm_type: data_scale`, `scale_value: 0.003921568627451`, `cal_data_type: float32`
- `compile_mode: latency`, `debug: true`

Use `calibration_type: default` and `jobs: 1` except for `yolo26m-reid-market`. Its recipes set `calibration_type: max` and `max_percentile: 0.9999` with `jobs: 1` on X5 and `jobs: 2` on S boards.

For this variant the Market-1501 FP32 mAP is 75.368%. Drops use unrounded scores. The 0.9999 setting keeps the drop below 5 pp on all boards.

| Board | Comparison setting | mAP | Drop (pp) | mAP at 0.9999 | Drop (pp) |
| --- | --- | ---: | ---: | ---: | ---: |
| X5 | max 1.0 | 61.624% | 13.743 | 71.163% | 4.205 |
| S100 | default 0.99995 | 70.092% | 5.275 | 70.589% | 4.778 |
| S100P | default 0.99995 | 70.092% | 5.275 | 70.589% | 4.778 |
| S600 | default 0.99995 | 70.022% | 5.346 | 70.580% | 4.788 |

<a id="compile"></a>
## Compile

From `$WORK_DIR` on the host, mount the workspace and `$SRC` at their original paths inside the matching OE container. Choose a YAML whose `output_model_file_prefix` matches the desired model.

```bash
X5=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8-py310
S=ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0
oe() {
  image=$1
  shift
  docker run --rm --network none --shm-size=4g -v "$PWD:$PWD" -w "$PWD" -v "$SRC:$SRC:ro" "$image" "$@"
}
oe "$X5" hb_mapper makertbin --model-type onnx --config "$SRC/ptq_yamls/x5/yolo26n_reid_bayese_448x448_nv12.yaml"
oe "$S" hb_compile -c "$SRC/ptq_yamls/s/yolo26n_reid_nashe_448x448_nv12.yaml"
```

- For Market-1501 use the `_reid_market_` recipe, e.g. `yolo26n_reid_market_bayese_448x448_nv12.yaml`.
- For S100P or S600 select the `nashm` or `nashp` filename in place of `nashe`.

<a id="validation"></a>
## Check the result

Check the calibration batches and compiler warnings, then inspect both X5 and S input graphs in `$WORK_DIR`.

```bash
python3 - <<'PYTHON'
import onnx
for path in ("onnx/yolo26n-reid_op11.onnx", "onnx/yolo26n-reid_op17.onnx"):
    model = onnx.load(path)
    onnx.checker.check_model(model)
    image, = model.graph.input
    output, = model.graph.output
    assert [d.dim_value for d in image.type.tensor_type.shape.dim] == [1, 3, 448, 448]
    assert [d.dim_value for d in output.type.tensor_type.shape.dim] == [1, 512]
PYTHON
```

Copy the compiled file as described below. From `samples/vision/yolo26_reid` on X5, inspect the model and check that the 512 values have unit norm.

```bash
set -e
model=model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
sha256sum "$model"
hrt_model_exec model_info --model_file "$model"
bash runtime/python/run.sh --target x5 --model-path "$model" --output result
python3 - <<'PYTHON'
import json, math
from pathlib import Path
embedding = json.loads(Path("result/embedding.json").read_text())
assert len(embedding) == 512
assert abs(math.sqrt(sum(v * v for v in embedding)) - 1.0) < 1e-9
PYTHON
```

Use the [evaluator](../evaluator/README.md#command) for Market-1501 retrieval and Python/C++ comparison. Compare your scores with the [board results](../evaluator/README.md#reference-results).

<a id="artifacts"></a>
## Artifacts

Copy `$WORK_DIR/work/<prefix>/<prefix>.bin` (X5) or `.hbm` (S series) to the board's [`model/<target>/`](../model/README.md#local-paths). For a separate local copy, use `--model-path`.

<a id="known-gaps"></a>
## Additional preparation

- Keep the upstream revision, package versions and weight SHA-256 with the export manifest.
- Load the matching OE image before running Docker with `--network none`. For inference with precompiled models, follow the [download guide](../model/README.md#preparation).
