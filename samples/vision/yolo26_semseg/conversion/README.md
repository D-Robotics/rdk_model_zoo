English | [简体中文](README_cn.md)

# YOLO26 SemSeg · Conversion

<a id="source-model"></a>
## Source model and graph boundary

Use a trusted Ultralytics YOLO26 ADE20K .pt and its independently verified SHA-256. Record package versions and revision with the output. [AGPL-3.0](UPSTREAM_NOTICE.md)

<a id="directory"></a>
## Directory structure

export.py extracts logits, batch_flex.py adapts attention reshapes, prepare_calibration.py checks splits, ptq_yamls/ holds 20 templates.

<a id="toolchain-targets"></a>
## Toolchains and target recipes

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

Keep the same workspace. Use 100 training images with zero SHA-256 overlap against 2,000 validation images. X5 reads raw RGB float32, S reads normalized .npy tensors.

```bash
python3 "$SRC/prepare_calibration.py" --source /data/ADEChallengeData2016/images/training --validation /data/ADEChallengeData2016/images/validation --output calibration --count 100
```

<a id="compile"></a>
## Compile

In the corresponding OE containers mount the workspace and SRC at identical paths. Run the matching command from /data/semseg.

```bash
hb_mapper makertbin --model-type onnx --config "$SRC/ptq_yamls/x5/yolo26n_sem_ade20k_bayese_640x640_nv12.yaml"
hb_compile -c "$SRC/ptq_yamls/s/yolo26n_sem_ade20k_nashe_640x640_nv12.yaml"
```

<a id="validation"></a>
## Validation and interpretation

Verify batch-eight calibration in the compiler log. Compare the original graph and extracted logits via the evaluator before board checks.

<a id="artifacts"></a>
## Output artifacts

Copy `work/<prefix>/<prefix>.bin` or .hbm into `model/<target>/` on the board. [model](../model/README.md)

<a id="known-gaps"></a>
## Validation limits

Templates await OE validation and accuracy tuning. No board metrics are claimed.
