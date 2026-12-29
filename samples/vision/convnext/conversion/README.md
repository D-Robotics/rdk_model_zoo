English | [简体中文](README_cn.md)

# ConvNeXt conversion

<a id="source-model"></a>
## Source models and weights

The recipe `convnext_atto_d2_x5.yaml` builds the `atto-d2` artifact from
[timm/convnext_atto.d2_in1k](https://huggingface.co/timm/convnext_atto.d2_in1k/tree/435c0a8d02d5b872e90c8cde36887465982cb399)
(Apache-2.0), revision `435c0a8d02d5b872e90c8cde36887465982cb399`.
The weight SHA-256 is `0f70bc49f1896c8c15af857d2d1d418abfaf097a62b4e29a35e6e65b752f5953`.
The small Atto/Femto/Pico/Nano variants are timm extensions to the ConvNeXt
architecture from [A ConvNet for the 2020s](https://arxiv.org/abs/2201.03545).

### Pinned timm weights

Download `model.safetensors` from the linked revision. Match the checkpoint and YAML to the model name in [converted.json](converted.json).

| timm model | Revision | X5 recipe |
| --- | --- | --- |
| `convnext_femto.d1_in1k` | [`1e0c02df687c`](https://huggingface.co/timm/convnext_femto.d1_in1k/blob/1e0c02df687c47abf0819e1a4f858293e17e0c50/README.md) | [timm-femto-d1-in1k](recipes/timm-femto-d1-in1k_x5.yaml) |
| `convnext_pico.d1_in1k` | [`0d879cb0cfd9`](https://huggingface.co/timm/convnext_pico.d1_in1k/blob/0d879cb0cfd9b851a13f007d3ed170dd049f1476/README.md) | [timm-pico-d1-in1k](recipes/timm-pico-d1-in1k_x5.yaml) |
| `convnext_nano.d1h_in1k` | [`fe9cba6df2f1`](https://huggingface.co/timm/convnext_nano.d1h_in1k/blob/fe9cba6df2f17352639e23ca89e1aa6b37f51462/README.md) | [timm-nano-d1h-in1k](recipes/timm-nano-d1h-in1k_x5.yaml) |

<a id="directory"></a>
## Directory

```text
conversion/
├── export.py
├── prepare_calibration.py
├── convnext_atto_d2_x5.yaml
├── recipes/                         # target-specific YAMLs
├── converted.json                   # frozen X5 source records
└── converted_targets_20261103.json   # exact S artifacts, recipes and checksums
```

<a id="toolchain-targets"></a>
## Toolchains and targets

For X5 (`bayes-e`), use the x86 Linux image `registry.d-robotics.cc/deliver/ai_toolchain_ubuntu_20_x5_gpu:v1.2.8` with hb_mapper 1.24.3, hbdk 3.49.15 and HBRT 3.15.55.0.

For the S-series timm recipes, use SDK 3.7.0 with hb_compile 3.5.3, HMCT 2.6.5 and HBDK 4.7.5. Select `nash-e` for S100, `nash-m` for S100P or `nash-p` for S600.

<a id="export"></a>
## Export

`export.py` loads local safetensors strictly without downloading a changing
`pretrained=True` checkpoint. It exports fixed 1×3×224×224 RGB float32 ONNX
(opset 11), simplifies/checks the graph and compares logits against PyTorch
with ONNX Runtime CPU on one deterministic input. The adjacent `.export.json`
records input, output, source hashes and versions.

```bash
# Repository root, export environment: torch 2.8.0, timm 1.0.20,
# safetensors, onnx 1.17.0, onnxsim 0.4.36, onnxruntime 1.19.2.
python3 samples/vision/convnext/conversion/export.py --variant atto \
  --checkpoint /path/to/pinned/model.safetensors \
  --output /path/to/run/convnext_atto_d2_224x224.onnx
python3 samples/vision/convnext/conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 \
  --output /path/to/run/calibration_rgb_f32
cp samples/vision/convnext/conversion/convnext_atto_d2_x5.yaml /path/to/run/compile.yaml
# X5 OE container, cwd /path/to/run; resolve recipe paths inside this container.
hb_mapper checker --model convnext_atto_d2_224x224.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
hb_model_info compiled/convnext_atto_d2_bayese_224x224_nv12.bin
hb_perf compiled/convnext_atto_d2_bayese_224x224_nv12.bin
```

### Export a pinned timm checkpoint

Use a new working directory for each checkpoint. From the repository root, prepare 200 JPEG or PNG images and run the [shared exporter](../../../../utils/tools/classification_conversion/README.md). Replace the example paths with your own.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model convnext_femto.d1_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
```

The exporter checks reparameterization and compares PyTorch and ONNX Runtime CPU logits on a fixed random input and one calibration image. Keep `model.export.json` alongside `model.onnx` for calibration.

<a id="calibration"></a>
## Calibration and runtime contract

`prepare_calibration.py` freezes a sorted image set and writes raw float32
RGB/NCHW tensors using `numpy.tofile` (`.rgb`, **not** `.npy`). Values remain
0–255. It uses the same Pillow bicubic shorter-edge 256 / rounded center crop
224 geometry as the native `atto-d2` runtime. Mapper fuses ImageNet mean/scale;
do not normalize twice. The adjacent manifest records source/tensor hashes,
count and producer identity. Keep calibration images/tensors private.

The recipe declares BT.601 video-range NV12 runtime input, matching OpenCV's
native conversion, and float32 1,000-class logits output. It uses default PTQ,
latency/O3 and the unique output prefix `convnext_atto_d2_bayese_224x224_nv12`.
The emitted file is registered separately as native variant `atto-d2`.
See [model artifacts](../model/README.md) and [runtime](../runtime/python/README.md).

### Calibration for pinned weights

- X5 uses the raw RGB/NCHW float32 `.rgb` files from the export step. Mapper applies the checkpoint normalization.
- S-series PTQ uses normalized `.npy` tensors in the ONNX input range. Keep the NV12 mean and scale in the runtime recipe. Use the export record from the same checkpoint.

For S-series Atto D2, pass `--model convnext_atto.d2_in1k` to the shared exporter above to generate the normalization record.

From the repository root, prepare S100 inputs in a separate directory. Change `--target` for S100P or S600.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/run/model.export.json \
  --output /path/to/s-run/calibration/normalized
```

<a id="compile"></a>
## Compile

For X5 Atto D2, use the Mapper commands in [Export](#export).

### X5 timm recipes

Copy the YAML from the repository root. Run Mapper inside the X5 OE container in `/path/to/run`.

```bash
cp samples/vision/convnext/conversion/recipes/timm-femto-d1-in1k_x5.yaml /path/to/run/compile.yaml
# In the X5 OE container, cwd /path/to/run:
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S-series INT16 compilation

Choose the YAML for your board and variant. Generate separate PTQ, BC, NodeInfo and OE outputs for each target. The recipes use INT16 activations and O1 optimization, with float32 output logits.

| S-series variant | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-femto-d1-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_femto_d1_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_femto_d1_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_femto_d1_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-nano-d1h-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_nano_d1h_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_nano_d1h_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_nano_d1h_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-pico-d1-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_pico_d1_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_pico_d1_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_pico_d1_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-atto-d2-s-int16-cpuptq-o1-20261104` | [YAML](recipes/timm_atto_d2_s_int16_cpuptq_o1_20261104_s100_model.yaml) | [YAML](recipes/timm_atto_d2_s_int16_cpuptq_o1_20261104_s100p_model.yaml) | [YAML](recipes/timm_atto_d2_s_int16_cpuptq_o1_20261104_s600_model.yaml) |

To compile `timm-femto-d1-in1k-s-int16-o1-20261103` for S100, copy the files from the repository root, then run `hb_compile` in the S SDK container. Mount the work directory at the same path.

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/convnext/conversion/recipes/timm_femto_d1_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
# In the S SDK container
cd /path/to/s-run
hb_compile -c compile.yaml
hb_model_info compiled/model/convnext_femto_d1_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm
```

<a id="validation"></a>
## Validate the compiled model

For Atto D2 CPU PTQ, compare all floating-point outputs from the source and SDK CPU environments on three fixed images and one deterministic random input. Use `atol=1e-4` and `rtol=1e-3`.

Check the X5 BIN with `hb_perf` and `hrt_model_exec`, or inspect the HBM with `hb_model_info`. For the pinned models, check for 224×224 NV12 input and 1,000 float32 logits. Use the OE report and NodeInfo to diagnose conversion.

On the matching board, run the [Python sample](../runtime/python/README.md#usage) from the repository root. Replace the model path with the compiled file for `atto-d2` and check the Top-5 labels and scores.

```bash
python3 samples/vision/convnext/runtime/python/main.py --target x5 \
  --asset-id x5:convnext:convnext_atto_d2_bayese_224x224_nv12.bin \
  --model-path /path/to/convnext_atto_d2_bayese_224x224_nv12.bin
```

<a id="artifacts"></a>
## Artifacts

Publish the BIN and
SHA256SUMS under `rdk_model_zoo_web/rdk_x5/convnext/`; store versioned companions
under `rdk_model_zoo_web/assets/rdk_x5/convnext/<model-stem>/v1/`.

The pinned recipes write X5 files to `compiled/*.bin` and S-series files to `compiled/model/*.hbm`. See the [model list](../model/README.md#artifacts) for deployment paths and [S-series metadata](converted_targets_20261103.json) for recipe hashes, calibration counts and checksums.

Atto D2 CPU PTQ produces the following HBM files.

| Target | Native variant | Manifest filename | SHA-256 | Bytes |
| --- | --- | --- | --- | ---: |
| s100 | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `s100/convnext_atto_d2_nashe_224x224_nv12_float_int16_cpuptq_20261104_20261103_o1.hbm` | `f7eb82c0c0254226b1bde5b25eb5c8ad94e68ca29925d38ae07ffb977755cfc6` | 7766808 |
| s100p | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `s100p/convnext_atto_d2_nashm_224x224_nv12_float_int16_cpuptq_20261104_20261103_o1.hbm` | `24ee0ede15c7354b0a9f6379299e38d852eaf94e7679c24ff018c91b872759ea` | 7655960 |
| s600 | `timm-atto-d2-s-int16-cpuptq-o1-20261104` | `s600/convnext_atto_d2_nashp_224x224_nv12_float_int16_cpuptq_20261104_20261103_o1.hbm` | `d8a4c3663d916f951c9257e52ef0c42fe8355633182772b1fd972f1300f8f65d` | 9055384 |

<a id="known-gaps"></a>
## X5 reference configurations

`ConvNeXt_atto.yaml`, `ConvNeXt_femto.yaml` and `ConvNeXt_nano.yaml` come from `rdk_x5@ac11571`. Check the ONNX paths before use (atto → femto, femto → external atto, nano → pico). All three use the output prefix `ConvNeXt-deploy_224x224_nv12`. Use `convnext_atto_d2_x5.yaml` for Atto D2.
