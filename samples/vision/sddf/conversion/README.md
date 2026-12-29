English | [简体中文](README_cn.md)

# SDDF conversion for RDK X5

<a id="source-model"></a>
## Source model

Build a mixed INT8 + INT16 BIN from the published [SDDF weights](https://modelscope.cn/models/yifengzhan/SDDF) or a matching PyTorch checkpoint (`.pth`). Select the same size as the checkpoint.

<a id="directory"></a>
## Directory

[convert.sh](convert.sh) checks out the [SDDF-RDKX5 recipe](https://github.com/Zh1fen/SDDF-RDKX5/tree/27d85049bc79679d46d895c7b38c4cc9c9c0e7ba) under `$HOME/.cache/rdk-sddf/<revision>`. To reuse a clean checkout at that revision, set `SDDF_WORKSPACE` to its path.

- `recipes/` contains the export and compilation scripts.
- `build/sddf-<size>/` contains the ONNX, BIN and checksums.

<a id="toolchain-targets"></a>
## Toolchain

- Use x86-64 Linux or WSL 2 with Git, Bash, curl and access to the Docker Engine daemon.
- The script uses `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8` for the X5 `bayes-e` architecture.

<a id="export"></a>
## Export

The [build commands](#compile) run both steps automatically.

1. `recipes/prepare.sh` prepares dependencies. `recipes/sddf/build.sh` exports the visual head and text projection and fuses them into one ONNX graph.
2. `recipes/sddf/rewrite_peak.py` rewrites the peak coordinate calculation. The graph takes RGB float32 NCHW input of shape `(1, 3, 640, 640)`.

<a id="calibration"></a>
## Calibration

The recipe fetches 48 OVCOD-D training images for 640 × 640 RGB NCHW calibration. It uses max calibration at percentile 0.99995 and selects INT16 for sensitive nodes.

<a id="compile"></a>
## Build

From the Model Zoo root, choose `s`, `m`, `l` or `all`. The script calls `hb_mapper makertbin` with the mapper YAML for each size. The second example uses your own M checkpoint.

```bash
bash samples/vision/sddf/conversion/convert.sh s
bash samples/vision/sddf/conversion/convert.sh m /path/to/sddf-m.pth
```

<a id="validation"></a>
## Validate

Check the S build from the recipe root on the host.

```bash
sha256sum -c build/sddf-s/artifacts.sha256
```

Copy the BIN to the Model Zoo root on X5. Run the following and check the owl in `sddf-results/result.jpg`. Use the same BIN for [evaluation](../evaluator/README.md).

```bash
python3 samples/vision/sddf/runtime/python/main.py --target x5 --model ./sddf-s-sf-glu-bpu.bin
```

<a id="artifacts"></a>
## Artifacts

X5 BINs accept 640 × 640 NV12 and embed 87 OVCOD-D classes. Replace `sddf-s` in both paths with `sddf-m` or `sddf-l` for the other sizes.

- ONNX · `build/sddf-s/sddf-s-sf-glu-bpu.onnx`
- BIN · `build/sddf-s/output/sddf-s-sf-glu-bpu.bin`

<a id="known-gaps"></a>
## Building all sizes

Use `all` to build S, M and L in sequence with the published weights. A custom checkpoint requires a single size.

```bash
bash samples/vision/sddf/conversion/convert.sh all
```
