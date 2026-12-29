English | [简体中文](README_cn.md)

# EfficientViT conversion

This directory provides conversion assets: the single reference
PTQ YAML (`EfficientViT_MSRA_m5_config.yaml`). Prepare variant-matched ONNX graphs and calibration data at the paths specified by each YAML, then use the OE compile steps below.

<a id="source-model"></a>
## Source model

EfficientViT-MSRA m5 (paper [EfficientViT: Memory Efficient Vision
Transformer with Cascaded Group
Attention](https://arxiv.org/abs/2305.07027), reference implementation
[microsoft/Cream/EfficientViT](https://github.com/microsoft/Cream/tree/main/EfficientViT)).
The YAML expects the EfficientViT-MSRA m5 ONNX graph at `./efficientvit_m5.onnx`.

### Pinned timm weights

Download `model.safetensors` from the linked revision. Match the checkpoint and YAML to the model name in [converted.json](converted.json).

| timm model | Revision | X5 recipe |
| --- | --- | --- |
| `efficientvit_m5.r224_in1k` | [`e45d80f65cd8`](https://huggingface.co/timm/efficientvit_m5.r224_in1k/blob/e45d80f65cd8ef0964ab526dd4f8025abbff4e19/README.md) | [timm-m5-r224-in1k](recipes/timm-m5-r224-in1k_x5.yaml) |

<a id="directory"></a>
## Directory structure

```text
conversion/
├── recipes/                      # Target-specific timm YAML files
├── converted.json                # X5 weights and export settings
├── converted_targets_20261103.json  # S-series models and checksums
├── EfficientViT_MSRA_m5_config.yaml  # Configuration
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="toolchain-targets"></a>
## Toolchain and targets

Run model conversion on an x86 Linux host inside the RDK X5 OpenExplorer
Docker (march `bayes-e`). Prepare the toolchain with `hb_mapper`, `hb_perf`, and `hrt_model_exec`; offline Docker images are available from the D-Robotics developer forum ([topic 35229](https://forum.d-robotics.cc/t/topic/35229)).

For the S-series timm recipes, use SDK 3.7.0 with hb_compile 3.5.3, HMCT 2.6.5 and HBDK 4.7.5. Select `nash-e` for S100, `nash-m` for S100P or `nash-p` for S600.

<a id="export"></a>
## Export

Export ONNX from the `timm` implementation for EfficientViT_MSRA:

1. Install the required packages such as `timm`, `onnx`, and `onnxsim`.
2. Create the pretrained `efficientvit_m5` model.
3. Export the model with `torch.onnx.export` using a `1x3x224x224` dummy
   input.
4. Simplify the exported ONNX model with `onnxsim`.
5. Compile the simplified ONNX model in the OE environment (see Compile).

Name the resulting file `efficientvit_m5.onnx` and place it in this directory, or set the YAML `onnx_model` to its actual path.

### Export a pinned timm checkpoint

Use a new working directory for each checkpoint. From the repository root, prepare 200 JPEG or PNG images and run the [shared exporter](../../../../utils/tools/classification_conversion/README.md). Replace the example paths with your own.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model efficientvit_m5.r224_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
```

The exporter checks reparameterization and compares PyTorch and ONNX Runtime CPU logits on a fixed random input and one calibration image. Keep `model.export.json` alongside `model.onnx` for calibration.

<a id="calibration"></a>
## Calibration

Prepare `./calibration_data_rgb_f32` as float32 RGB `.npy` data for 224x224
inputs. The YAML uses `calibration_type: 'max'` and
`max_percentile: 0.99999`; use its normalization values: mean
`123.675 116.28 103.53`, scale `0.01712475 0.017507 0.01742919`.

### Calibration for pinned weights

- X5 uses the raw RGB/NCHW float32 `.rgb` files from the export step. Mapper applies the checkpoint normalization.
- S-series PTQ uses normalized `.npy` tensors in the ONNX input range. Keep the NV12 mean and scale in the runtime recipe. Use the export record from the same checkpoint.

From the repository root, prepare S100 inputs in a separate directory. Change `--target` for S100P or S600.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/run/model.export.json \
  --output /path/to/s-run/calibration/normalized
```

<a id="compile"></a>
## Compile

In the OE environment, with both inputs prepared:

```bash
# cwd: this conversion directory
# input: ./efficientvit_m5.onnx + ./calibration_data_rgb_f32
# output: working_dir 'EfficientViT_msra_224x224_nv12', emitted
#         EfficientViT_msra_224x224_nv12.bin; deploy with the manifest filename
hb_mapper checker --config EfficientViT_MSRA_m5_config.yaml
hb_mapper makertbin --config EfficientViT_MSRA_m5_config.yaml
```

The YAML sets `compile_mode: 'latency'` / `optimize_level: 'O3'` and places
28 attention `Softmax` nodes on the BPU with int16 I/O via `node_info` (the
cascaded-group-attention structure). It carries no `debug_mode` and no
`set_all_nodes_int16` optimization.

### X5 timm recipes

Copy the YAML from the repository root. Run Mapper inside the X5 OE container in `/path/to/run`.

```bash
cp samples/vision/efficientvit/conversion/recipes/timm-m5-r224-in1k_x5.yaml /path/to/run/compile.yaml
# In the X5 OE container, cwd /path/to/run:
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S-series INT16 compilation

Choose the YAML for your board and variant. Generate separate PTQ, BC, NodeInfo and OE outputs for each target. The recipes use INT16 activations and O1 optimization, with float32 output logits.

| S-series variant | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-m5-r224-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_m5_r224_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_m5_r224_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_m5_r224_in1k_s_int16_o1_20261103_s600_model.yaml) |

To compile `timm-m5-r224-in1k-s-int16-o1-20261103` for S100, copy the files from the repository root, then run `hb_compile` in the S SDK container. Mount the work directory at the same path.

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/efficientvit/conversion/recipes/timm_m5_r224_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
# In the S SDK container
cd /path/to/s-run
hb_compile -c compile.yaml
hb_model_info compiled/model/efficientvit_m5_r224_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm
```

<a id="validation"></a>
## Validate the compiled model

Check the X5 BIN with `hb_perf` and `hrt_model_exec`, or inspect the HBM with `hb_model_info`. For the pinned models, check for 224×224 NV12 input and 1,000 float32 logits. Use the OE report and NodeInfo to diagnose conversion.

On the matching board, run the [Python sample](../runtime/python/README.md#usage) from the repository root. Replace the model path with the compiled file for `m5` and check the Top-5 labels and scores.

```bash
python3 samples/vision/efficientvit/runtime/python/main.py --target x5 \
  --asset-id x5:efficientvit:EfficientViT_m5_224x224_nv12.bin \
  --model-path /path/to/EfficientViT_m5_224x224_nv12.bin
```

<a id="artifacts"></a>
## Recipe files

Use this SHA-256 digest to check the X5 reference YAML.

| File | SHA-256 |
| --- | --- |
| `EfficientViT_MSRA_m5_config.yaml` | `65915fea82515c66457d1ac48051bd8172f97155e89dc9b9a65499dfcb13312c` |

The pinned recipes write X5 files to `compiled/*.bin` and S-series files to `compiled/model/*.hbm`. See the [model list](../model/README.md#artifacts) for deployment paths and [S-series metadata](converted_targets_20261103.json) for recipe hashes, calibration counts and checksums.

<a id="known-gaps"></a>
## Additional preparation

- Prepare the ONNX graph as `./efficientvit_m5.onnx` and calibration data under `./calibration_data_rgb_f32` as float32 RGB `.npy` for 224x224 input.
- Use `calibration_type: 'max'`, `max_percentile: 0.99999`, mean `123.675 116.28 103.53`, and scale `0.01712475 0.017507 0.01742919`.
- The YAML emits `EfficientViT_msra_224x224_nv12.bin`; name the deployed file `EfficientViT_m5_224x224_nv12.bin` to match the manifest.
- Run the checker and compiler commands above with this YAML.
