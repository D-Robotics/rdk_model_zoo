English | [简体中文](README_cn.md)

# EfficientFormerV2 conversion

This directory provides conversion assets: the three reference
PTQ YAMLs (`EfficientFormerv2_s0_config.yaml`, `EfficientFormerv2_s1_config.yaml`,
`EfficientFormerv2_s2_config.yaml`). Prepare variant-matched ONNX graphs and calibration data at the paths specified by each YAML, then use the OE compile steps below.

<a id="source-model"></a>
## Source model

EfficientFormerV2-S0/S1/S2 (paper [EfficientFormerV2: Rethinking Vision
Transformers for MobileNet Size and
Speed](https://arxiv.org/abs/2212.08059)). The YAMLs expect `./efficientformerv2_s0.onnx`, `./efficientformerv2_s1.onnx`, and `./efficientformerv2_s2.onnx`; export each matching variant to its YAML path.

### Pinned timm weights

Download `model.safetensors` from the linked revision. Match the checkpoint and YAML to the model name in [converted.json](converted.json).

| timm model | Revision | X5 recipe |
| --- | --- | --- |
| `efficientformerv2_s0.snap_dist_in1k` | [`aa226e91a076`](https://huggingface.co/timm/efficientformerv2_s0.snap_dist_in1k/blob/aa226e91a076e760bc7957e5990f19f6ae322c5f/README.md) | [timm-s0-snap-dist-in1k](recipes/timm-s0-snap-dist-in1k_x5.yaml) |
| `efficientformerv2_s1.snap_dist_in1k` | [`0c1fc60a0e89`](https://huggingface.co/timm/efficientformerv2_s1.snap_dist_in1k/blob/0c1fc60a0e89b6309d9de451cdacc11ac0a8b987/README.md) | [timm-s1-snap-dist-in1k](recipes/timm-s1-snap-dist-in1k_x5.yaml) |
| `efficientformerv2_s2.snap_dist_in1k` | [`1c56a7635500`](https://huggingface.co/timm/efficientformerv2_s2.snap_dist_in1k/blob/1c56a76355000c79568559d34ba3fa24416b5107/README.md) | [timm-s2-snap-dist-in1k](recipes/timm-s2-snap-dist-in1k_x5.yaml) |

<a id="directory"></a>
## Directory structure

```text
conversion/
├── recipes/                      # Target-specific timm YAML files
├── converted.json                # X5 weights and export settings
├── converted_targets_20261103.json  # S-series models and checksums
├── EfficientFormerv2_s0_config.yaml  # Configuration
├── EfficientFormerv2_s1_config.yaml  # Configuration
├── EfficientFormerv2_s2_config.yaml  # Configuration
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

Export ONNX models for the selected upstream EfficientFormerV2 variant with `timm`:

1. Install the required Python packages such as `timm`, `onnx`, and
   `onnxsim`.
2. Create the target EfficientFormerV2 model with `timm.models.create_model`,
   such as `efficientformerv2_s0`, `efficientformerv2_s1`, or
   `efficientformerv2_s2`.
3. Export the model with `torch.onnx.export` using a `1x3x224x224` dummy
   input.
4. Simplify the ONNX model with `onnxsim.simplify`.
5. Compile the simplified ONNX model in the OE environment (see Compile).

The resulting files must be named `efficientformerv2_s0.onnx` /
`efficientformerv2_s1.onnx` / `efficientformerv2_s2.onnx` and placed in
this directory (or the YAMLs' `onnx_model` adjusted).

### ONNX export example

Run this example in the x86 export environment with PyTorch installed. The simplification step also requires `onnxsim`. Match the exported filename to `onnx_model` in the selected YAML.

Install timm and ONNX in the export environment.

```shell
pip install timm onnx
```

This example exports `efficientformerv2_s0`. Change the model and file names together for other variants.

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.efficientformer_v2 import efficientformerv2_s0, efficientformerv2_s1, efficientformerv2_s2

def count_parameters(onnx_model_path):
    # Load the ONNX model
    model = onnx.load(onnx_model_path)
    # Get the initializers (weights in the model)
    initializer = model.graph.initializer

    # Calculate the total number of parameters
    total_params = 0
    for tensor in initializer:
        # Get the dimensions of each weight
        dims = tensor.dims
        # Calculate the number of parameters in this weight (product of all dimensions)
        params = 1
        for dim in dims:
            params *= dim
        total_params += params

    return total_params

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model('efficientformerv2_s0', pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "efficientformerv2_s0.onnx"

    torch.onnx.export(
        model,
        dummy_input,
        onnx_file_path,
        opset_version=11,
        verbose=True,
        input_names=["data"],  # Input name
        output_names=["output"],  # Output name
    )

    # Simplify the ONNX model
    model_simp, check = simplify(onnx_file_path)

    if check:
        print("Simplified model is valid.")
        simplified_onnx_file_path = "efficientformerv2_s0.onnx"
        onnx.save(model_simp, simplified_onnx_file_path)
        print(f"Simplified model saved to {simplified_onnx_file_path}")
    else:
        print("Simplified model is invalid!")

    onnx_model_path = simplified_onnx_file_path  # Replace with your ONNX model path
    total_params = count_parameters(onnx_model_path)
    print(f"Total number of parameters in the model: {total_params}")
```

### Export a pinned timm checkpoint

Use a new working directory for each checkpoint. From the repository root, prepare 200 JPEG or PNG images and run the [shared exporter](../../../../utils/tools/classification_conversion/README.md). Replace the example paths with your own.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model efficientformerv2_s0.snap_dist_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
```

The exporter checks reparameterization and compares PyTorch and ONNX Runtime CPU logits on a fixed random input and one calibration image. Keep `model.export.json` alongside `model.onnx` for calibration.

<a id="calibration"></a>
## Calibration

All three YAMLs
expect `./calibration_data_rgb_f32` (float32 RGB `.npy`) and use
`calibration_type: 'max'` with per-variant `max_percentile`: S0 and S1
`0.999`, S2 `0.9995`. Apply the YAML numerics to calibration data (mean
`123.675 116.28 103.53`, scale `0.01712475 0.017507 0.01742919`,
224x224).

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

In the OE environment, with both inputs prepared, compile the matching
variant:

```bash
# cwd: this conversion directory
# input: ./efficientformerv2_s0.onnx + ./calibration_data_rgb_f32
# output: working_dir 'EfficientFormerv2_s0_int16_model_output', emitted
#         .bin named by output_model_file_prefix (see below)
hb_mapper checker --config EfficientFormerv2_s0_config.yaml
hb_mapper makertbin --config EfficientFormerv2_s0_config.yaml
```

Each X5 YAML sets `output_model_file_prefix` to
`EfficientFormerv2_s{0,1,2}_224x224_nv12`, so the emitted `.bin` name
reproduces the manifest basenames
(`EfficientFormerv2_s0_224x224_nv12.bin`,...) with no rename step, and
each variant compiles into its own `working_dir` with no collision.

All three YAMLs set `compile_mode: 'latency'` / `optimize_level: 'O3'` and
carry `node_info` Softmax int16 placements (5 nodes for S0/S1, 10 for S2).
S0 additionally sets `debug_mode: "dump_calibration_data"` and
`optimization: "set_all_nodes_int16"`; S1/S2 omit these settings.

### X5 timm recipes

Copy the YAML from the repository root. Run Mapper inside the X5 OE container in `/path/to/run`.

```bash
cp samples/vision/efficientformerv2/conversion/recipes/timm-s0-snap-dist-in1k_x5.yaml /path/to/run/compile.yaml
# In the X5 OE container, cwd /path/to/run:
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S-series INT16 compilation

Choose the YAML for your board and variant. Generate separate PTQ, BC, NodeInfo and OE outputs for each target. The recipes use INT16 activations and O1 optimization, with float32 output logits.

| S-series variant | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-s0-snap-dist-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_s0_snap_dist_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s0_snap_dist_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s0_snap_dist_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s1-snap-dist-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_s1_snap_dist_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s1_snap_dist_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s1_snap_dist_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-s2-snap-dist-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_s2_snap_dist_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_s2_snap_dist_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_s2_snap_dist_in1k_s_int16_o1_20261103_s600_model.yaml) |

To compile `timm-s0-snap-dist-in1k-s-int16-o1-20261103` for S100, copy the files from the repository root, then run `hb_compile` in the S SDK container. Mount the work directory at the same path.

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/efficientformerv2/conversion/recipes/timm_s0_snap_dist_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
# In the S SDK container
cd /path/to/s-run
hb_compile -c compile.yaml
hb_model_info compiled/model/efficientformerv2_s0_snap_dist_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm
```

<a id="validation"></a>
## Validate the compiled model

Check the X5 BIN with `hb_perf` and `hrt_model_exec`, or inspect the HBM with `hb_model_info`. For the pinned models, check for 224×224 NV12 input and 1,000 float32 logits. Use the OE report and NodeInfo to diagnose conversion.

On the matching board, run the [Python sample](../runtime/python/README.md#usage) from the repository root. Replace the model path with the compiled file for `s0` and check the Top-5 labels and scores.

```bash
python3 samples/vision/efficientformerv2/runtime/python/main.py --target x5 \
  --asset-id x5:efficientformerv2:EfficientFormerv2_s0_224x224_nv12.bin \
  --model-path /path/to/EfficientFormerv2_s0_224x224_nv12.bin
```

<a id="artifacts"></a>
## Recipe files

Use these SHA-256 digests to check the three reference YAML files.

| File | SHA-256 |
| --- | --- |
| `EfficientFormerv2_s0_config.yaml` | `a0415f8a4a3f75976be1c8a5a0bf30aa9874b95ee5f61ec10d6ee7147c5d4351` |
| `EfficientFormerv2_s1_config.yaml` | `530d78e7d2e28eb57832b2f8d48d7d1d8f4de5359b127eac915922be6353fcc9` |
| `EfficientFormerv2_s2_config.yaml` | `b35d73d6059f5e7765f415eac1863a72792d0e090d6c04640e1164b4814ad699` |

The pinned recipes write X5 files to `compiled/*.bin` and S-series files to `compiled/model/*.hbm`. See the [model list](../model/README.md#artifacts) for deployment paths and [S-series metadata](converted_targets_20261103.json) for recipe hashes, calibration counts and checksums.

<a id="known-gaps"></a>
## Additional preparation

- Prepare the matching ONNX graph for each `efficientformerv2_s*.onnx` input and float32 RGB `.npy` data under `./calibration_data_rgb_f32`, following the selected YAML's 224x224 normalization (mean `123.675 116.28 103.53`, scale `0.01712475 0.017507 0.01742919`).
- S0 sets `debug_mode: "dump_calibration_data"` and `optimization: "set_all_nodes_int16"`; S1/S2 omit these settings.
- S0 uses `working_dir: 'EfficientFormerv2_s0_int16_model_output'`; S1/S2 use `EfficientFormerv2_s{1,2}_224x224_nv12`.
- Run each variant in its YAML-selected output directory with the commands above.
