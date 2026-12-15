English | [简体中文](README_cn.md)

# SDDF conversion for X5

<a id="source-model"></a>
## Source model

Use the published [SDDF weights](https://modelscope.cn/models/yifengzhan/SDDF) or provide a matching checkpoint. Run from the repository root on x86-64 Linux or WSL 2.

<a id="directory"></a>
## Directory

[convert.sh](convert.sh) checks out the [pinned recipe](https://github.com/Zh1fen/SDDF-RDKX5/tree/27d85049bc79679d46d895c7b38c4cc9c9c0e7ba) in `$HOME/.cache/rdk-sddf/<revision>`. Set `SDDF_WORKSPACE` to reuse a clean checkout.

<a id="toolchain-targets"></a>
## Toolchain

Install Git, Bash, curl and Docker Engine with access to the daemon. The recipe prepares `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8` for `bayes-e`.

<a id="export"></a>
## Export

`recipes/prepare.sh` prepares dependencies. The build exports the visual head and text projection, fuses the graph, then rewrites the peak coordinates in `recipes/sddf/rewrite_peak.py`.

<a id="calibration"></a>
## Calibration

The recipe fetches 48 OVCOD-D training images. Calibration uses RGB NCHW at 640 × 640, max percentile 0.99995 and node-specific INT16 overrides.

<a id="compile"></a>
## Build

Choose s, m, l or all. For custom weights select one size. Each command runs export and `hb_mapper makertbin` with the matching mapper YAML.

```bash
bash samples/vision/sddf/conversion/convert.sh s
bash samples/vision/sddf/conversion/convert.sh m /path/to/sddf-m.pth
```

<a id="validation"></a>
## Validate

Check `artifacts.sha256` from the recipe directory. Copy the BIN to X5 and pass it to `runtime/python/main.py --model` and the [evaluator](../evaluator/README.md).

<a id="artifacts"></a>
## Artifacts

ONNX input · RGB float32 NCHW 1x3x640x640.

`build/sddf-s/sddf-s-sf-glu-bpu.onnx` → `build/sddf-s/output/sddf-s-sf-glu-bpu.bin` · NV12 640 × 640 · 87 classes.

<a id="known-gaps"></a>
## Model sizes

All sizes use INT8 + INT16 mixed precision. Run `bash samples/vision/sddf/conversion/convert.sh all` to build S, M and L in sequence.
