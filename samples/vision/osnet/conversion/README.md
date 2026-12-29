English | [简体中文](README_cn.md)

# OSNet X5 conversion

<a id="source-model"></a>
## Source model

Use the pinned PyTorch [source](../third_party/README.md) and the [official x1.0 Market1501 checkpoint](https://drive.google.com/file/d/1vduhq5DpN2q1g4fYEZfPI17MJeh9qyrA/view). Download that checkpoint to /inputs/osnet_x1_0_market1501.pth. SHA-256 is 2809d3227f7d078f6045f7feb874a34d0684f0e0057b264b99adccf7d4519154. Source SHA-256 is c7c1c29187d6330f859c91da229271531920464c7011aec13842a086b2263cae; the original upstream Git commit is unknown.

<a id="directory"></a>
## Directory

prepare.py exports the spatial head, prepares calibration and base configs, and derives the late-INT8 config. All generated weights/data/runs are written to the explicit workspace outside Git.

<a id="toolchain-targets"></a>
## Toolchain and targets

Run in an existing openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8-py310 environment: hb_mapper 1.24.3, HBDK 3.49.15, PyTorch 1.13.0+cpu, ONNX 1.12.0 and ONNX Runtime 1.16.2, with NumPy/Pillow/PyYAML. Target: X5 bayes-e. /repo must map the complete repository, /inputs the prepared files, /work a new writable workspace.

<a id="export"></a>
## Export

```bash
python3 /repo/samples/vision/osnet/conversion/prepare.py prepare \
  --source-file /repo/samples/vision/osnet/third_party/osnet.py \
  --weights /inputs/osnet_x1_0_market1501.pth \
  --dataset /inputs/Market-1501-v15.09.15 --workspace /work
```
Strictly load the 751-class checkpoint. Replace inference Linear/BN1d with equivalent 1×1 Conv/BN2d, export opset 11, and compare 16 images against the source float model. ONNX input is [1,3,256,128] float32 and output is [1,512,1,1].

<a id="calibration"></a>
## Calibration

Prepare Market-1501-v15.09.15 with bounding_box_train/query/bounding_box_test as described in the evaluator guide. The same prepare command selects 128 training images with seed 20261029; train/query identities must not overlap. It checks 12936/3368/15913 split sizes. Calibration tensors are planar RGB float32 [0,255]. Fused mean is 123.675,116.28,103.53; scale is 0.0171247538316637,0.0175070028011204,0.0174291938997821. Runtime uses different signed RGB-minus-128 bytes.

<a id="compile"></a>
## Compile

```bash
hb_mapper checker --model-type onnx \
  --model /work/weights/osnet_x1_0_spatial.onnx --march bayes-e
hb_mapper makertbin --config /work/runs/spatial-rgb-int16/config.yaml --model-type onnx
python3 /repo/samples/vision/osnet/conversion/prepare.py late8 --workspace /work
hb_mapper makertbin --config /work/runs/spatial-rgb-late8/config.yaml --model-type onnx
# Optional fast INT8 comparison
hb_mapper makertbin --config /work/runs/spatial-rgb/config.yaml --model-type onnx
```
Configs use latency/O3/jobs=8. The accuracy-first config requests set_all_nodes_int16, with compiler fallbacks retained. late8 selects conv4/conv5/projection nodes from the optimized float graph and assigns INT8 input/output. Inspect actual placement; the high-precision model is not all-INT16.

<a id="validation"></a>
## Validate artifacts

Inspect compiler logs and quant-info. On X5, use the native model-info command below, then collect full Market1501 features using evaluator/main.py after registering the newly verified artifact identity.

Compute the SHA-256 and measure accuracy for each new BIN. The `matching.OSNet` API accepts custom models with compatible tensors. The CLI requires a registered artifact.

```bash
hrt_model_exec model_info --model_file=/work/runs/spatial-rgb-late8/compiled/osnet_x1_0.bin
```

<a id="artifacts"></a>
## Artifacts

/work/weights/osnet_x1_0_spatial.onnx is the source graph; `/work/runs/<variant>/config.yaml` is the compile config; compiled/osnet_x1_0.bin is the X5 deployment model. Keep export.json, calibration_manifest.json, full compiler report and subsequent board results with each source/weight pair.

<a id="known-gaps"></a>
## Additional preparation

Use the checkpoint above, the licensed Market1501 dataset and the matching OE toolchain. Start with an empty workspace so the calibration and output directories are new.

### Reuse an existing BIN with a new FP32 baseline

`export` uses the pinned source and checkpoint, verifies the spatial head, and exports FP32 ONNX without creating calibration data or rebuilding the BIN. It requires the complete query/gallery splits. The `prepare` command continues to require the independent full training split.

```bash
python3 samples/vision/osnet/conversion/prepare.py export --weights /absolute/market1501.pth --dataset /absolute/Market1501 --workspace /absolute/new/export-run
```

For S-series, use `prepare.py export-s` and `prepare_s.py` with nash-e (S100), nash-m (S100P) or nash-p (S600). See [S-series conversion and calibration](../evaluator/S_SERIES.md) and [precompiled models](../model/README.md).
