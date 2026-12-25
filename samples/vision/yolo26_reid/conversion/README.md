English | [简体中文](README_cn.md)

# YOLO26 ReID · Conversion

<a id="source-model"></a>
## Source model and graph boundary

Obtain a trusted YOLO26-ReID checkpoint or normalized ONNX for the MSMT17 variants `yolo26{n,s,m,l,x}-reid`, or a trusted Market-1501 checkpoint for `yolo26{n,s,m,l,x}-reid-market`, place the selected file in `$WEIGHTS_DIR` and set `SHA256` from the release digest. A `.onnx` input must be a standard static FP32 graph with an NCHW RGB image input and one 512-element output produced by a final `Div` of a `BatchNormalization` (`normalized embedding`); the exporter fixes the input to `[1, 3, 448, 448]` and cuts at the pre-normalization feature. A `.pt` input must load through Ultralytics `YOLO` as a `ReidModel` with `embed_dim == 512`, `train_args.imgsz == 448` and Market-1501 training data. Record package versions and the upstream revision with the output. [AGPL-3.0](UPSTREAM_NOTICE.md)

Use fresh output paths for every export. No checkpoint, dataset or compiled artifact is included in this repository.

<a id="directory"></a>
## Directory structure

`export.py` validates and exports a normalized ONNX or Market-1501 `.pt` for X5 or S OE. `prepare_calibration.py` verifies the Market-1501 split and writes the X5 and S calibration inputs. `ptq_yamls/` holds 40 templates: 10 variants for X5 under `x5/` and 30 templates for `s100`, `s100p` and `s600` combinations under `s/`.

<a id="toolchain-targets"></a>
## Toolchains and target recipes

- Ultralytics YOLO26-ReID source providing `ReidModel`; export dependencies are torch, onnx, onnxruntime, onnxslim, NumPy and OpenCV.
- X5 OE `v1.2.8` (`openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8-py310`) · `hb_mapper makertbin` · `optimize_level: O3` · default calibration except for `yolo26m-reid-market` · `optimization: set_Softmax_input_int8,set_Softmax_output_int8`
- S OE `v3.7.0` (`ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0`) · `hb_compile` · `optimize_level: O2` · default calibration except for `yolo26m-reid-market` · `extra_params: input_no_padding=true, output_no_padding=true`

> **X5 · `yolo26m-reid-market` · Market-1501**
>
> FP32 mAP was 75.368%. Both runs used `calibration_type: max`. Drops use unrounded scores.
>
> **Selected (`max_percentile: 0.9999`)**: achieved 71.163% mAP, a 4.205 pp drop within the 5 pp limit.
>
> **Reference (`max_percentile: 1.0`)**: achieved 61.624% mAP, a 13.743 pp drop.

**S series · `yolo26m-reid-market` · Market-1501**

FP32 mAP was 75.368%. Default calibration selected 0.99995, exceeding the 5 pp drop limit on all three boards. The selected recipes use `calibration_type: max`, `max_percentile: 0.9999` and `jobs: 2`. Drops use unrounded scores.

| Target | Default 0.99995 mAP | Drop (pp) | Selected 0.9999 mAP | Drop (pp) |
|---|---:|---:|---:|---:|
| S100 | 70.092% | 5.275 | 70.589% | 4.778 |
| S100P | 70.092% | 5.275 | 70.589% | 4.778 |
| S600 | 70.022% | 5.346 | 70.580% | 4.788 |

All recipes use `input_type_rt: nv12`, `input_type_train: rgb`, `input_layout_train: NCHW`, `norm_type: data_scale`, `scale_value: 0.003921568627451`, `cal_data_type: float32`, `compile_mode: latency`, `debug: true`. All other recipes use `jobs: 1`. X5 recipes expect `./onnx/<name>_op11.onnx` and `./calibration/x5`; S recipes expect `./onnx/<name>_op17.onnx` and `./calibration/s`.

| Target | march | Variant | Acquisition | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | bayese · .bin |
| s100 | nash-e | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x, n-market/s-market/m-market/l-market/x-market | download | nashp · .hbm |

Use X5 OE `hb_mapper makertbin` with opset 11 or S OE `hb_compile` with opset 17.

<a id="export"></a>
## Export

In a Python environment with torch, a ReID-enabled ultralytics package, onnx, onnxruntime, onnxslim, NumPy and OpenCV, start in this directory. Set `WORK_DIR`, `WEIGHTS_DIR` and the trusted input digest `SHA256`, keeping outputs outside the repository.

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

For a Market-1501 checkpoint use a `.pt` source; repeat the command for each variant and `-market` suffix. Each `.pt` export writes `<output-stem>.normalized.onnx` next to the compiler input as the upstream reference graph and records the output digest in `manifest.json` in the output directory.

```bash
for op in 11 17; do
  python3 "$SRC/export.py" --weights "$WEIGHTS_DIR/yolo26n-reid-market.pt" --sha256 "$SHA256" --opset "$op" --output "onnx/yolo26n-reid-market_op${op}.onnx"
done
```

The exporter checks the input SHA-256 before loading it, rejects existing outputs, verifies `--weights`/`--output` suffixes, compares the extracted graph against the source with three seeded normalized 512-dimensional embeddings (`atol=2e-4`, `rtol=1e-4`), and updates `manifest.json` only after the staged output is complete. X5 export lowers the verified graph to opset 11 with `ir_version=7`; S export keeps opset 17 or lowers a verified opset-20 graph to opset 17 with `ir_version=8`.

<a id="calibration"></a>
## Calibration

Keep the same workspace. Prepare a source directory containing 32 JPEG crops selected from Market-1501 `bounding_box_train`; `prepare_calibration.py` checks SHA-256 overlap against all 23,100 images (3,368 in `query` and all 19,732 in `bounding_box_test`, including `-1_*` distractors). This strict superset of the 19,281 evaluation images must have zero overlap with calibration. X5 reads headerless float32 NCHW RGB files with values in [0, 255]; S reads normalized NCHW `.npy` tensors divided by 255. The default `--count` is 32.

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

The script rejects an existing output path, incomplete validation splits, duplicate calibration files and any SHA-256 overlap. It creates an `x5/` directory of raw float32 `.bin` files, an `s/` directory of normalized `.npy` files and a `manifest.json` with the calibration hashes, validation count and overlap count.

<a id="compile"></a>
## Compile

In the corresponding OE containers mount the workspace and SRC at identical paths. Run the matching command from `$WORK_DIR`. The 40 YAML templates cover every target/variant combination; choose the recipe whose `output_model_file_prefix` matches the desired artifact name.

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

For Market-1501 variants use the `_reid_market_` recipe names, for example `yolo26n_reid_market_bayese_448x448_nv12.yaml`. For S100P or S600 replace the recipe's `nashe` suffix with `nashm` or `nashp` and the matching march `nash-m` or `nash-p`.

<a id="validation"></a>
## Validation and interpretation

Check exported graphs in the conversion workspace. After installing the matching artifact, run the second block from the sample root on the board. Replace the X5 `n` target and artifact together for other boards and variants.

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

```bash
set -e
model=model/x5/yolo26n-reid.bpu_bayese_448x448_nv12.bin
sha256sum "$model"
bash runtime/python/run.sh --target x5 --model-path "$model" --output result
python3 - <<'PYTHON'
import json, math
from pathlib import Path
embedding = json.loads(Path("result/embedding.json").read_text())
assert len(embedding) == 512
assert abs(math.sqrt(sum(v * v for v in embedding)) - 1.0) < 1e-9
PYTHON
```

Verify calibration batch logs and compiler warnings, then run the [evaluator](../evaluator/README.md) on Market-1501 for accuracy and Python/C++ parity checks.

<a id="artifacts"></a>
## Output artifacts

Copy `work/<prefix>/<prefix>.bin` or `.hbm` from the conversion workspace into `model/<target>/` on the board. [model](../model/README.md)

<a id="known-gaps"></a>
## Additional preparation and validation limits

- All 40 target/variant combinations completed board accuracy, 100-crop parity and throughput validation; the tuning results above apply to X5 and the S series on Market-1501. See [expected results](../README.md#expected-results).
- The downloader checks the byte count and SHA-256 of each model from public OSS.
- You must supply the trusted YOLO26-ReID weights (MSMT17 or Market-1501), the complete Market-1501 dataset and the matching OE container images. Verify all SHA-256 digests before exporting or compiling and keep them with the conversion manifest.
