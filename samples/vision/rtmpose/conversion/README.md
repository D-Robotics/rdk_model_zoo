English | [简体中文](README_cn.md)

# RTMPose conversion

<a id="source-model"></a>
## Source models

Use [MMPose RTMPose](https://github.com/open-mmlab/mmpose/tree/v1.3.2/projects/rtmpose) checkpoints for hand5 M, AIC/COCO S and COCO-WholeBody M. [weights.json](weights.json) pins each official URL and full SHA-256. See [NOTICE](../NOTICE).

<a id="directory"></a>
## Directory

- `weights.json` lists checkpoint URLs and SHA-256 digests.
- `export.py` exports a static ONNX graph and checks it against PyTorch.
- `compile.py` prepares calibration tensors, writes YAML and runs OE.

<a id="toolchain-targets"></a>
## Toolchains and targets

On x86 Linux with Python 3.10, use a separate environment for each step. Mount the same external workspace `D` and run the setup block from the repository root in each environment.

- **Export** — A fresh Python environment with the packages below
- **X5** — OE 1.2.8-py310 with `hb_mapper` 1.24.3
- **S series** — OE 3.7.0 with `hb_compile` and HBDK 4.7.5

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
## Export static ONNX

Install the export dependencies. For offline use, pass the pinned checkpoint with `--weights FILE`. Use a separate output directory for each target and `--variant`.

```bash
python3 -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install numpy==1.23.5 onnx==1.15.0 onnxruntime==1.19.0 opencv-python==4.6.0.66 mmengine==0.10.7 mmcv==2.1.0 mmdet==3.3.0 xtcocotools==1.14.3 mmpose==1.3.2 -f https://download.openmmlab.com/mmcv/dist/cpu/torch2.1/index.html
```

The exporter loads the state dict strictly, checks ONNX and compares both named heads with PyTorch on three fixed inputs (`atol=1e-4`, `rtol=1e-3`). Keep `manifest.json` alongside `model.onnx`.

On X5, the hand and whole-body models split a 7×7×768 projection into two 7×7×384 convolutions along the input channels to fit the 32767 limit. The sum includes the bias once. The reference uses the original PyTorch projection, and the compiler may run the final reshapes on CPU.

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
## Calibration crops

Start with 100–500 representative training crops from outside the evaluation set. Put tightly cropped JPG or PNG files in one directory, one hand or person per file. `compile.py` expands each crop by 1.25 and writes float32 RGB channels in CHW order.

- **X5** — The mapper takes RGB values in 0–255 before NV12 conversion.
- **S series** — Use `(RGB − [123.675,116.28,103.53]) / [58.395,57.12,57.375]`.

For a trial INT8 build, generate nine crops from the bundled image. Replace them with representative training crops before measuring accuracy.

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
## Compile in OE

Use a fresh output directory for each build and keep calibration crops fixed. The default INT8 recipe uses max calibration (X5 percentile 0.9999, S 1.0), one core, two jobs and O1. For a shorter S-series build, try `--optimize-level O0`.

### Precision options

Choose at most one option. Both keep the existing weights and I/O formats.

- **`--tail-int16`** requests INT16 only for input 0 of GAU and cls_x/cls_y MatMul nodes.
  - X5 uses `node_info.InputType0`.
  - S-series boards use `quant_config.node_config.input0`.
- **`--activation-int16` on X5** requests INT16 for input 0 of constant-weight Conv and MatMul layers after the image input. Dynamic GAU products keep compiler defaults.
- **`--activation-int16` on S** requests INT16 activations via `quant_config.model_config.all_node_type`.

With `--activation-int16`, max calibration uses percentile 0.99999 for X5 wholebody-133 to limit GAU outliers and 1.0 otherwise. Check actual layer precision in compiler logs. For each build, measure board latency and compare SimCC logits on NV12 input and paired AP.

### X5 with INT16 activations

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
## Validate the graph

Run each `model_info` command in its matching OE environment.

- Check the march and inputs (`image` or `image_y/image_uv`) against the target table.
- Check `simcc_x` and `simcc_y` against the variant table. X5 may append a singleton axis. Argmax runs on the CPU.

```bash
hrt_model_exec model_info --model_file "$D/build/compiled/rtmpose_body_17_x5.bin"
hrt_model_exec model_info --model_file "$D/s100-build/compiled/rtmpose_body_17_s100.hbm"
```

Copy the BIN to the same path on X5 and compare SHA-256 with the build above. Run from the repository root and check for 17 `[x, y, score]` triples and `$D/results/pose.png`.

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
