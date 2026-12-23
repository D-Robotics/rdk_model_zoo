English | [简体中文](README_cn.md)

# RTMPose conversion

<a id="source-model"></a>
## Source models

[MMPose RTMPose](https://github.com/open-mmlab/mmpose/tree/v1.3.2/projects/rtmpose) hand5 M, AIC/COCO S and COCO-WholeBody M. [weights.json](weights.json) pins each official URL and full SHA-256. See [NOTICE](../NOTICE).

<a id="directory"></a>
## Directory

`export.py` builds static graphs. `compile.py` writes calibration tensors and YAML and invokes OE. `weights.json` is the checkpoint registry.

<a id="toolchain-targets"></a>
## Toolchains

Use x86 Linux, Python 3.10 and separate environments for export, X5 OE 1.2.8-py310 (`hb_mapper` 1.24.3) and S OE 3.7.0 (`hb_compile`, HBDK 4.7.5). Run from the repository root and share the external `D` directory between environments.

```bash
export D="$HOME/rtmpose-work"
mkdir -p "$D"
export PYTHONPATH="$PWD"
```

| Target | march | opset | NV12 | File |
| --- | --- | --- | --- | --- |
| x5 | bayes-e | 11 | packed | `rtmpose_<id>_x5.bin` |
| s100 | nash-e | 17 | Y + UV | `rtmpose_<id>_s100.hbm` |
| s100p | nash-m | 17 | Y + UV | `rtmpose_<id>_s100p.hbm` |
| s600 | nash-p | 17 | Y + UV | `rtmpose_<id>_s600.hbm` |

| Variant | id | H × W | simcc_x | simcc_y |
| --- | --- | --- | --- | --- |
| hand-21 | hand_21 | 256 × 256 | 1×21×512 | 1×21×512 |
| body-17 | body_17 | 256 × 192 | 1×17×384 | 1×17×512 |
| wholebody-133 | wholebody_133 | 256 × 192 | 1×133×384 | 1×133×512 |

<a id="export"></a>
## Static ONNX

In a fresh environment install dependencies, then run the desired export. Use `--weights FILE` for an offline checkpoint. Change `--variant` and use separate output directories per graph. The exporter checks a strict state dict, ONNX graph and both named logits on three deterministic inputs against PyTorch (`atol=1e-4`, `rtol=1e-3`). Keep `manifest.json` alongside `model.onnx`.

```bash
python3 -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install numpy==1.23.5 onnx==1.15.0 onnxruntime==1.19.0 opencv-python==4.6.0.66 mmengine==0.10.7 mmcv==2.1.0 mmdet==3.3.0 xtcocotools==1.14.3 mmpose==1.3.2 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html
```

For X5 hand and whole-body graphs the exporter partitions the 7×7×768 projection into two 7×7×384 convolutions along the input channels. Their sum includes the bias once. Each kernel fits the 32767 limit. The reference is the original unsplit PyTorch output. The compiler may place final reshapes on CPU.

### X5

```bash
python3 -m samples.vision.rtmpose.conversion.export --target x5 --variant body-17 --output-dir "$D/export"
```

### S100 / S100P / S600

```bash
for T in s100 s100p s600; do
  python3 -m samples.vision.rtmpose.conversion.export --target "$T" --variant body-17 --output-dir "$D/$T-export"
done
```

<a id="calibration"></a>
## Calibration

Use a flat folder of tight JPG/PNG crops, one hand or person per file. Start with 100–500 representative training crops, excluding evaluation images. `compile.py` reads all files, expands each full crop by 1.25 and writes float32 RGB CHW. X5 mapper consumes 0–255 before NV12 conversion. S consumes (RGB − [123.675,116.28,103.53]) / [58.395,57.12,57.375]. For a smoke build only, generate nine crops from the bundled image.

```bash
mkdir -p "$D/people"
python3 - "$D/people" <<'END'
import cv2, sys
from pathlib import Path
im = cv2.imread('datasets/coco/assets/bus.jpg')
for i,(x,y,r,b) in enumerate([(48,390,245,905),(221,400,345,860),(667,375,809,878)]):
    for j in range(3):
        crop = im[y-j*10:b+j*10,x-j*6:r+j*6]
        assert cv2.imwrite(str(Path(sys.argv[1])/f'{i}-{j}.png'), crop)
END
```

<a id="compile"></a>
## Build in OE

Use a fresh output directory. INT8 max calibration uses percentile 0.9999 on X5 and 1.0 on S, O1, one core, two jobs. If paired accuracy drops, repeat with `--tail-int16` in a new directory. Only GAU and cls_x/cls_y MatMul first inputs are requested as INT16 via X5 `node_info.InputType0` or S `quant_config.node_config.input0`. Check actual precision in compiler logs and compare again.

For an accuracy comparison, use `--activation-int16` in a separate build. This option and `--tail-int16` are mutually exclusive. S targets request INT16 activations through `quant_config.model_config.all_node_type`. X5 requests INT16 input 0 on constant-weight Conv and MatMul layers after the image input. Dynamic GAU products stay at compiler defaults. Max calibration uses 0.99999 for X5 wholebody-133 to limit GAU outliers and 1.0 otherwise. Use `--optimize-level O0` for a shorter S build or keep the O1 default. Benchmark each build separately. Weights and I/O keep their existing formats. Inspect the compiled layer types and measure latency on the target.

Use representative single-person or single-hand crops from images disjoint from evaluation. Keep crops fixed across builds to isolate precision changes. Check the SimCC logits on actual NV12 inputs as well as paired AP. The compiler's cosine report alone cannot establish accuracy.

```bash
python3 -m samples.vision.rtmpose.conversion.compile --export-dir "$D/export" --images "$D/people" --output-dir "$D/build-a16" --activation-int16
```

### X5 · hb_mapper makertbin

```bash
python3 -m samples.vision.rtmpose.conversion.compile --export-dir "$D/export" --images "$D/people" --output-dir "$D/build"
sha256sum "$D/build/compiled/rtmpose_body_17_x5.bin"
```

### S100 / S100P / S600 · hb_compile

```bash
for T in s100 s100p s600; do
  python3 -m samples.vision.rtmpose.conversion.compile --export-dir "$D/$T-export" --images "$D/people" --output-dir "$D/$T-build"
done
```

<a id="validation"></a>
## Validate

Run each info command in its own OE environment. Verify march, `image` or `image_y/image_uv`, `simcc_x` and `simcc_y` against the matrix. X5 may add a trailing singleton. Argmax stays on CPU. Copy the BIN to X5, run and check 17 triples.

```bash
hrt_model_exec model_info --model_file "$D/build/compiled/rtmpose_body_17_x5.bin"
hrt_model_exec model_info --model_file "$D/s100-build/compiled/rtmpose_body_17_s100.hbm"
```

```bash
export D="$HOME/rtmpose-work"
export MODEL="$D/build/compiled/rtmpose_body_17_x5.bin"
bash samples/vision/rtmpose/runtime/python/run.sh --target x5 --variant body-17 --image datasets/coco/assets/bus.jpg --bbox 48,390,245,905 --model-path "$MODEL" --output-dir "$D/results"
```

<a id="artifacts"></a>
## Artifacts

Under each build directory, `compiled/` contains the file in the matrix. Keep `inputs.json` (ordered image hashes), `calibration/` and `config.yaml` for reproducibility.

<a id="known-gaps"></a>
## Additional preparation

Bring licensed crops and matching board libraries. Whole-frame calibration with multiple people can distort the range of the logits. Verify on a held-out split with the [evaluator](../evaluator/README.md).
