English | [简体中文](README_cn.md)

# YOLO26 SemSeg · Conversion

<a id="source-model"></a>
## Source model and graph boundary

On the remote host, obtain `yolo26{n,s,m,l,x}-sem-ade20k.pt` from the trusted Ultralytics release, place the selected file in `/data` and set `SHA256` from the release digest. Prepare the [official ADE20K split](../evaluator/README.md#dataset) including images/training. Use a fresh output path for each export.

Use a trusted Ultralytics YOLO26 ADE20K .pt and its independently verified SHA-256. Record package versions and revision with the output. [AGPL-3.0](UPSTREAM_NOTICE.md)

<a id="directory"></a>
## Directory structure

export.py extracts logits, batch_flex.py adapts attention reshapes, prepare_calibration.py checks splits, ptq_yamls/ holds 20 templates.

<a id="toolchain-targets"></a>
## Toolchains and target recipes

- Ultralytics `8.4.153`
- X5 OE `v1.2.8` · hb_mapper `1.24.3` · hbdk `3.49.15` · horizon_nn `1.1.0` · O3/default · set_Softmax_input_int8,set_Softmax_output_int8
- S OE `v3.7.0` · hb_compile `3.5.3` · hbdk `4.7.5` · hmct `2.6.5` · O2/default

| Target | march | Variant | Python / C++ | Artifact |
|---|---|---|---|---|
| x5 | bayes-e | n/s/m/l/x | manual | bayese · .bin |
| s100 | nash-e | n/s/m/l/x | manual | nashe · .hbm |
| s100p | nash-m | n/s/m/l/x | manual | nashm · .hbm |
| s600 | nash-p | n/s/m/l/x | manual | nashp · .hbm |

Use X5 OE hb_mapper with opset 11 or S OE hb_compile with opset 17.

<a id="export"></a>
## Export

On a remote export host with torch, ultralytics, onnx, NumPy and OpenCV, start in this directory. Set SHA256 to the trusted checkpoint digest. Work outside the repository.

```bash
SRC="$PWD"
mkdir -p /data/semseg/onnx
cd /data/semseg
for op in 11 17; do
  python3 "$SRC/export.py" --weights /data/yolo26n-sem-ade20k.pt --sha256 "$SHA256" --opset "$op" --output "onnx/yolo26n-sem-ade20k_op${op}.onnx"
done
```

<a id="calibration"></a>
## Calibration

Keep the same workspace. Use 32 training images with zero SHA-256 overlap against 2,000 validation images. X5 reads raw RGB float32, S reads normalized .npy tensors.

```bash
mkdir selected || exit 1
for id in 284 286 392 1553 1775 2222 3600 4640 4811 5108 5777 6324 6613 8637 12261 12703 12884 12889 12941 15623 15731 16149 16295 16391 16669 16711 17793 19087 19251 19354 19597 19755; do
  cp "/data/ADEChallengeData2016/images/training/$(printf 'ADE_train_%08d.jpg' "$id")" selected/ || exit 1
done
python3 "$SRC/prepare_calibration.py" --source selected --validation /data/ADEChallengeData2016/images/validation --output calibration --count 32
```

<a id="compile"></a>
## Compile

In the corresponding OE containers mount the workspace and SRC at identical paths. Run the matching command from /data/semseg.

```bash
X5=openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8-py310
S=ai_toolchain_ubuntu_22_s100_s600_cpu:v3.7.0
oe() {
  image=$1
  shift
  docker run --rm --network none --shm-size=4g -v "$PWD:$PWD" -w "$PWD" -v "$SRC:$SRC:ro" "$image" "$@"
}
oe "$X5" hb_mapper makertbin --model-type onnx --config "$SRC/ptq_yamls/x5/yolo26n_sem_ade20k_bayese_640x640_nv12.yaml"
oe "$S" hb_compile -c "$SRC/ptq_yamls/s/yolo26n_sem_ade20k_nashe_640x640_nv12.yaml"
```

<a id="validation"></a>
## Validation and interpretation

Check both exported graphs in the remote workspace. After installing the matching artifact, run the second block from the sample root on the board. Replace the X5 n target and artifact together for other boards.

```bash
python3 - <<'PYTHON'
import onnx
for op in (11, 17):
    model = onnx.load(f"onnx/yolo26n-sem-ade20k_op{op}.onnx")
    onnx.checker.check_model(model)
    output, = model.graph.output
    assert [d.dim_value for d in output.type.tensor_type.shape.dim] == [1, 150, 80, 80]
PYTHON
```

```bash
set -e
model=model/x5/yolo26n-sem-ade20k.bpu_bayese_640x640_nv12.bin
sha256sum "$model"
bash runtime/python/run.sh --target x5 --model-path "$model" --output result
python3 - <<'PYTHON'
import cv2
im = cv2.imread("result/canvas.png", cv2.IMREAD_UNCHANGED)
assert im.shape == (640, 640) and im.dtype == "uint8" and im.max() < 150
PYTHON
```

Verify batch-eight calibration in the compiler log. Compare the original graph and extracted logits via the evaluator before board checks.

<a id="artifacts"></a>
## Output artifacts

Copy `work/<prefix>/<prefix>.bin` or .hbm into `model/<target>/` on the board. [model](../model/README.md)

<a id="known-gaps"></a>
## Validation limits

Stage 2A retained clean default recipes for all 20 artifacts. S100 n (-2.00 pp mIoU) and X5 x (-2.56 pp mIoU) remained below their floating-point baselines after two tuning rounds. Neither alternative gave a material gain. See the [sample results](../README.md#expected-results) and [evaluator results](../evaluator/README.md#reference-results) for final board measurements.
