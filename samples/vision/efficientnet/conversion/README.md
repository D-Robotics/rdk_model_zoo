English | [简体中文](README_cn.md)

# EfficientNet conversion

Use the S recipe below with its exporter scripts, calibration script, and
variant-specific YAMLs. For X5 B2/B3/B4, prepare the matching ONNX graph
and calibration inputs described under [Additional preparation](#known-gaps),
then compile with the corresponding X5 YAML.

<a id="source-model"></a>
## Source model

- S (lite0..lite4): EfficientNet-Lite checkpoints exported through `timm`
  (`tf_efficientnet_lite0.in1k`.. `tf_efficientnet_lite4.in1k`), the
  TensorFlow TPU EfficientNet-Lite family
  (<https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet>).
- X5 (b2/b3/b4): EfficientNet B2/B3/B4. Export the selected timm variant
  with `create_model → torch.onnx.export → onnxsim.simplify`, and record
  the checkpoint revision used for the ONNX graph.

### Pinned timm weights

Download `model.safetensors` from the linked revision. Match the checkpoint and YAML to the model name in [converted.json](converted.json).

| timm model | Revision | X5 recipe |
| --- | --- | --- |
| `efficientnet_b2.ra_in1k` | [`3577c4a7d847`](https://huggingface.co/timm/efficientnet_b2.ra_in1k/blob/3577c4a7d84723645311bb5a9e5086f1b62ec8e2/README.md) | [timm-b2-ra-in1k](recipes/timm-b2-ra-in1k_x5.yaml) |
| `efficientnet_b3.ra2_in1k` | [`0366a7551862`](https://huggingface.co/timm/efficientnet_b3.ra2_in1k/blob/0366a75518620e0f2077789202073759f2d61393/README.md) | [timm-b3-ra2-in1k](recipes/timm-b3-ra2-in1k_x5.yaml) |
| `efficientnet_b4.ra2_in1k` | [`442c00e15609`](https://huggingface.co/timm/efficientnet_b4.ra2_in1k/blob/442c00e15609ff467772913d230768706a406aca/README.md) | [timm-b4-ra2-in1k](recipes/timm-b4-ra2-in1k_x5.yaml) |

<a id="directory"></a>
## Directory structure

```text
conversion/
├── recipes/                      # Target-specific timm YAML files
├── converted.json                # X5 weights and export settings
├── converted_targets_20261103.json  # S-series models and checksums
├── EfficientNet_B2_config.yaml  # Configuration
├── EfficientNet_B3_config.yaml  # Configuration
├── EfficientNet_B4_config.yaml  # Configuration
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── efficientnet_lite0_config.yaml  # Configuration
├── efficientnet_lite1_config.yaml  # Configuration
├── efficientnet_lite2_config.yaml  # Configuration
├── efficientnet_lite3_config.yaml  # Configuration
├── efficientnet_lite4_config.yaml  # Configuration
├── get_calibration_data.py  # Python script
├── get_efficientnet_lite0_onnx.py  # Python script
├── get_efficientnet_lite1_onnx.py  # Python script
├── get_efficientnet_lite2_onnx.py  # Python script
├── get_efficientnet_lite3_onnx.py  # Python script
├── get_efficientnet_lite4_onnx.py  # Python script
├── timm2onnx_local.py  # Python script
└── x86_inference.py  # Python script
```

<a id="toolchain-targets"></a>
## Toolchain and targets

Run model conversion on an x86 Linux host inside the OpenExplorer Docker
for the target platform.

- S100: march `nash-e` (the shipped YAML value).
- S600: the same config with march changed to `nash-p` (edit the YAML or
  pass the toolchain's march override); quantization configuration is
  otherwise identical.
- X5: march `bayes-e`.

- OE resource entry (Docker + development package):
  <https://developer.d-robotics.cc/rdk_doc/rdk_s/Advanced_development/toolchain_development/overview>
- OE toolchain manual: <https://toolchain.d-robotics.cc/>

Toolchain resources:

- [OE Docker environment](https://forum.d-robotics.cc/t/topic/35229)

For the S-series timm recipes, use SDK 3.7.0 with hb_compile 3.5.3, HMCT 2.6.5 and HBDK 4.7.5. Select `nash-e` for S100, `nash-m` for S100P or `nash-p` for S600.

<a id="export"></a>
## Export

### EfficientNet-Lite

cwd: this `conversion/` directory. Install the export dependencies first
(`pip install timm onnx onnxsim` inside a suitable Python 3 environment),
then run the matching exporter, for example:

```bash
# input: timm checkpoint tf_efficientnet_lite0.in1k (downloaded by timm)
# output: ./tf_efficientnet_lite0.onnx (opset 11, onnxsim-simplified)
# output: script prints the parameter count and "Simplified model is valid."
python3 get_efficientnet_lite0_onnx.py
```

| Variant | Exporter | ONNX file | Prefix (== manifest basename) | Input |
| --- | --- | --- | --- | --- |
| lite0 | `get_efficientnet_lite0_onnx.py` | `tf_efficientnet_lite0.onnx` | `efficientnet_lite0_224x224_nv12` | 224x224 |
| lite1 | `get_efficientnet_lite1_onnx.py` | `tf_efficientnet_lite1.onnx` | `efficientnet_lite1_240x240_nv12` | 240x240 |
| lite2 | `get_efficientnet_lite2_onnx.py` | `tf_efficientnet_lite2.onnx` | `efficientnet_lite2_260x260_nv12` | 260x260 |
| lite3 | `get_efficientnet_lite3_onnx.py` | `tf_efficientnet_lite3.onnx` | `efficientnet_lite3_300x300_nv12` | 300x300 |
| lite4 | `get_efficientnet_lite4_onnx.py` | `tf_efficientnet_lite4.onnx` | `efficientnet_lite4_380x380_nv12` | 380x380 |

`timm2onnx_local.py` is an alternative helper for exporting from a
locally downloaded checkpoint file instead of the timm hub; edit its
`model_name` for the target variant.

### X5 B2/B3/B4 ONNX export example

Run this example in the x86 export environment with PyTorch installed. The simplification step also requires `onnxsim`. Match the exported filename to `onnx_model` in the selected YAML.

Install timm and ONNX in the export environment.

```shell
pip install timm onnx
```

This example exports `efficientnet_b2`. Change the model and file names together for other variants.

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.efficientnet import efficientnet_b2, efficientnet_b3, efficientnet_b4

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
    model = create_model('efficientnet_b2', pretrained=True)
    model.eval()

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "efficientnet_b2.onnx"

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
        simplified_onnx_file_path = "efficientnet_b2.onnx"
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
python3 utils/tools/classification_conversion/export.py --model efficientnet_b2.ra_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
```

The exporter checks reparameterization and compares PyTorch and ONNX Runtime CPU logits on a fixed random input and one calibration image. Keep `model.export.json` alongside `model.onnx` for calibration.

<a id="calibration"></a>
## Calibration

### EfficientNet-Lite

cwd: this `conversion/` directory. One script serves all five variants:

```bash
# input: ILSVRC2012_val_*.JPEG images (script uses the first 100 it finds)
# output: ./calibration_data_rgb/*.npy (float32), matching the YAMLs' cal_data_dir
# output: "成功生成 ... 个校准数据文件" (100 files listed)
python3 get_calibration_data.py
```

The preprocessing chain is `ShortSideResize(224) → CenterCrop(224) → HWC2CHW → Scale(255.0) → Mean([127,127,127]) → Scale(0.007843)`. Use the YAML values `mean_value: 127 127 127` and `scale_value: 0.007843 0.007843 0.007843`.

Before preparing calibration data:

1. The script's default `src_image_dir` points at the original
   OpenExplorer calibration directory
   (`../../../open_explorer/samples/ai_toolchain/.../calibration_data/imagenet/`),
   which does not exist in this repository. Edit `src_image_dir` to a
   directory containing your own ILSVRC2012 validation JPEGs before
   running.
2. The resize/crop is fixed at 224 for **all** variants (including the
   240/260/300/380 lite1..lite4 models); the recipe reuses one
   calibration set for every variant, as delivered.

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

### EfficientNet-Lite

cwd: this `conversion/` directory, inside the OE Docker, after export and
calibration:

```bash
# S100 build (input: ./tf_efficientnet_lite0.onnx + ./calibration_data_rgb)
# output: ./model_output/efficientnet_lite0_224x224_nv12.hbm
hb_compile --config efficientnet_lite0_config.yaml
```

For S600, change `march` from `nash-e` to `nash-p` in the YAML first (or
pass the toolchain's march override). The output prefix equals the
manifest basename exactly, so the emitted `.hbm` can be copied to
`model/s100/` or `model/s600/` unrenamed. Rebuilding is only needed when
changing the source model or conversion settings — the runtime sample
downloads the published artifacts.

Compile the X5 YAMLs with the corresponding X5 OE flow
(`hb_mapper`/`hb_compile` with the config file); see
[Additional preparation](#known-gaps) for the required graph and calibration inputs.

### X5 timm recipes

Copy the YAML from the repository root. Run Mapper inside the X5 OE container in `/path/to/run`.

```bash
cp samples/vision/efficientnet/conversion/recipes/timm-b2-ra-in1k_x5.yaml /path/to/run/compile.yaml
# In the X5 OE container, cwd /path/to/run:
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

### S-series INT16 compilation

Choose the YAML for your board and variant. Generate separate PTQ, BC, NodeInfo and OE outputs for each target. The recipes use INT16 activations and O1 optimization, with float32 output logits.

| S-series variant | S100 | S100P | S600 |
| --- | --- | --- | --- |
| `timm-b2-ra-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_b2_ra_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b2_ra_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b2_ra_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b3-ra2-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_b3_ra2_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b3_ra2_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b3_ra2_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b4-ra2-in1k-s-int16-o1-20261103` | [YAML](recipes/timm_b4_ra2_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b4_ra2_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b4_ra2_in1k_s_int16_o1_20261103_s600_model.yaml) |

To compile `timm-b2-ra-in1k-s-int16-o1-20261103` for S100, copy the files from the repository root, then run `hb_compile` in the S SDK container. Mount the work directory at the same path.

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/efficientnet/conversion/recipes/timm_b2_ra_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
# In the S SDK container
cd /path/to/s-run
hb_compile -c compile.yaml
hb_model_info compiled/model/efficientnet_b2_ra_in1k_nashe_224x224_nv12_float_int16_20261103_o1.hbm
```

<a id="validation"></a>
## Validate the compiled model

Use `x86_inference.py` in the x86 OE environment with `horizon_tc_ui` to compare Lite ONNX, HBIR and HBM output.

Check the X5 BIN with `hb_perf` and `hrt_model_exec`, or inspect the HBM with `hb_model_info`. For the pinned models, check for 224×224 NV12 input and 1,000 float32 logits. Use the OE report and NodeInfo to diagnose conversion.

On the matching board, run the [Python sample](../runtime/python/README.md#usage) from the repository root. Replace the model path with the compiled file for `lite0` and check the Top-5 labels and scores.

```bash
python3 samples/vision/efficientnet/runtime/python/main.py --target s100 \
  --asset-id s:efficientnet:s100/efficientnet_lite0_224x224_nv12.hbm \
  --model-path /path/to/efficientnet_lite0_224x224_nv12.hbm
```

<a id="artifacts"></a>
## Artifacts

The 16 reference files comprise three X5 YAMLs, five S YAMLs, five variant-specific
export scripts, the calibration script, `timm2onnx_local.py` and
`x86_inference.py`. The S YAMLs use
`working_dir: './model_output'`,
`calibration_type: 'max'`, `optimize_level: 'O2'`; the X5 YAMLs use
`calibration_type: 'default'`, `compile_mode: 'latency'`,
`optimize_level: 'O3'`, and B2/B4 carry `node_info` int16 placements
that B3 does not.

The pinned recipes write X5 files to `compiled/*.bin` and S-series files to `compiled/model/*.hbm`. See the [model list](../model/README.md#artifacts) for deployment paths and [S-series metadata](converted_targets_20261103.json) for recipe hashes, calibration counts and checksums.

<a id="known-gaps"></a>
## Additional preparation

- For X5, prepare B2/B3/B4 ONNX graphs and `./calibration_data_rgb_f32` float32 RGB `.npy` inputs.
- Apply the YAML values: mean `123.675 116.28 103.53`, scale `0.01712475 0.017507 0.01742919`, input 224x224.
- All three X5 YAMLs use `output_model_file_prefix: 'EfficientNet_224x224_nv12'` and `debug_mode: 'dump_calibration_data'`; B3 uses `working_dir: 'model_output'`, while B2/B4 use `'EfficientNet_224x224_nv12'`.
- Build each variant in an isolated directory and name its output with the matching manifest filename.
- Use the checker/compiler commands above and the X5 OE toolchain.
- For S100/S600, follow the complete `hb_compile` recipes earlier in this guide.
