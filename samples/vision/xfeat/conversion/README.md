English | [简体中文](README_cn.md)

# XFeat conversion

<a id="source-model"></a>
## Source

- [VeRLab XFeat](https://github.com/verlab/accelerated_features/tree/e92685f57f8318b18725c5c8c0bd28c7fe188d9a)
- PyTorch `weights/xfeat.pt` · [SHA-256](../UPSTREAM_NOTICE.md)

<a id="directory"></a>
## Directory

Use `export.py` for static ONNX, `calibration.py` for calibration image augmentation, and `compile.py` for calibration tensor generation, YAML configuration, and OE compilation.

<a id="toolchain-targets"></a>
## Toolchains

X5 OE 1.2.8 (`hb_mapper`), S OE 3.7.0 (`hb_compile`).

| Target | march | opset | NV12 | Python / C++ |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `xfeat_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `xfeat_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `xfeat_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `xfeat_s600.hbm` |

<a id="export"></a>
## Export

Run from the repository root. On the x86 host use S OE 3.7.0 with PyTorch 2.6 CPU, ONNX and ONNX Runtime. Share the external work directory between environments.

```bash
export D="$HOME/xfeat-work"
mkdir -p "$D"
git clone https://github.com/verlab/accelerated_features.git "$D/upstream"
git -C "$D/upstream" checkout e92685f57f8318b18725c5c8c0bd28c7fe188d9a
for op in 11 17; do
  python3 -m samples.vision.xfeat.conversion.export --upstream "$D/upstream" --opset "$op" --output-dir "$D/export$op"
done
```

The exporter verifies source and checkpoint hashes and replaces `unfold` with a fixed stride-8 one-hot convolution.

It compares each head against eager PyTorch using a seeded image with exact grayscale instance normalization before byte encoding. `manifest.json` records maximum errors, atol and rtol.

<a id="calibration"></a>
## Calibration

Use the three included images only to check conversion. For deployment replace them with representative camera frames.

```bash
mkdir -p "$D/cal"
cp datasets/coco/assets/{bus,kite}.jpg datasets/imagenet/asset/zebra_cls.jpg "$D/cal/"
```

The compiler scans one directory for JPEG, PNG or PPM images. The CPU standardizes pixels and encodes them as `clip(floor(128.5 + 32z), 0, 255)`. The graph frontend subtracts 128 and scales by 1/32.

Max calibration uses different inputs for each platform.

- **X5** — Supply raw encoded RGB in CHW layout.
- **S series** — Normalize RGB after a simulated BT.601 video-range NV12 round trip.

`calibration.py` keeps all originals and applies gamma correction to every fourth image in filename order, alternating exponents 1.8 and 0.65. This example generates 160 calibration images from COCO128 training frames.

Respect image licenses and keep the calibration set separate from HPatches.

```bash
curl -fL https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip -o "$D/coco128.zip"
echo "61e5e3028863d8ffc3b81d6a514603954889f0edd5e4b44c4ce60b2da99aeb8e  $D/coco128.zip" | sha256sum -c - && unzip -q "$D/coco128.zip" -d "$D"
python3 -m samples.vision.xfeat.conversion.calibration --images "$D/coco128/images/train2017" --output-dir "$D/cal160"
```

<a id="compile"></a>
## Compile

Set TARGET to the board ID above. Select an unused output path.

```bash
export D="$HOME/xfeat-work"
TARGET=s100
OP=17
if [ "$TARGET" = x5 ]; then OP=11; fi
python3 -m samples.vision.xfeat.conversion.compile --export-dir "$D/export$OP" --images "$D/cal" --target "$TARGET" --output-dir "$D/$TARGET"
```

If matching accuracy drops, add `--feats-int16` and use a fresh output directory. This affects only the input activation of the final `feats` convolution and keeps the compiler’s default weight precision. Recheck all metrics because the reliability branch also uses `feats`.

For losses across detection, reliability and descriptor branches, try the mixed precision profile below. Compare accuracy, inference latency and model size.

- `--sensitive-int16` targets only convolution input activations in `block3`, `block_fusion`, `keypoint_head` and `heatmap_head`. It is mutually exclusive with `--feats-int16`.
- `--max-percentile` accepts (0,1] and defaults to 0.9999 on X5 or 1.0 on S series boards.

```bash
python3 -m samples.vision.xfeat.conversion.compile --export-dir "$D/export$OP" --images "$D/cal160" --target "$TARGET" --output-dir "$D/${TARGET}_mixed" --max-percentile 0.9999 --sensitive-int16
```

<a id="validation"></a>
## Inspect and run

Inspect the compiler I/O summary for NV12 and three NCHW outputs with 64, 65 and 1 channels at 60×80.

```bash
cat "$D/export$OP/manifest.json"
cat "$D/$TARGET/config.yaml"
```

Copy the compiled directory to the same location on S100. From the repository root run this identity-pair check.

```bash
export D="$HOME/xfeat-work"
MODEL="$D/s100/compiled/xfeat_s100.hbm"
IMG=datasets/coco/assets/bus.jpg
bash samples/vision/xfeat/runtime/python/run.sh --target s100 --model-path "$MODEL" --image0 "$IMG" --image1 "$IMG" --output-dir "$D/pair"
```

<a id="artifacts"></a>
## Output paths

`$D/export{11,17}/model.onnx` → `$D/<target>/compiled/xfeat_<target>.bin` (X5) / `.hbm` (S).

<a id="known-gaps"></a>
## Deployment checks

NV12 clipping and rounding are outside the FP32 export tolerance. Use held-out [HPatches pairs](../evaluator/README.md) to assess end-to-end quality.
