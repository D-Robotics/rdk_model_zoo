English | [简体中文](README_cn.md)

# RepGhost conversion

<a id="source-model"></a>
## Source model

Use the matching PyTorch/timm RepGhost checkpoint and record its version, revision and digest before exporting each variant.

### Pinned timm checkpoints and recipes

For a `timm-` variant, follow the [timm conversion steps](#timm-conversion). Download `model.safetensors` from the selected revision and verify its SHA-256 against [converted.json](converted.json). The other X5 variants use the base configurations in this directory.

For S-series variants, append `-s-int16-o1-20261103` to the X5 variant name and use the YAML for the target board. See [S-series model records](converted_targets_20261103.json) for ONNX, calibration, compiler and output hashes.

| X5 variant | Checkpoint revision | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-100-in1k` | [3c79eee5f138](https://huggingface.co/timm/repghostnet_100.in1k/blob/3c79eee5f138318c2cb58957105b91bb50259b29/README.md) | [YAML](recipes/timm-100-in1k_x5.yaml) | [YAML](recipes/timm_100_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_100_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_100_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-111-in1k` | [03ffb284f8ea](https://huggingface.co/timm/repghostnet_111.in1k/blob/03ffb284f8ea7ae1c41a1c2617d4dab98d7cd9f4/README.md) | [YAML](recipes/timm-111-in1k_x5.yaml) | [YAML](recipes/timm_111_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_111_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_111_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-130-in1k` | [efb0a7881fad](https://huggingface.co/timm/repghostnet_130.in1k/blob/efb0a7881fada70cec140ce2810f9c0a7d416704/README.md) | [YAML](recipes/timm-130-in1k_x5.yaml) | [YAML](recipes/timm_130_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_130_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_130_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-150-in1k` | [577d935410a6](https://huggingface.co/timm/repghostnet_150.in1k/blob/577d935410a68c6efc6a0fee9f11f88f942ac690/README.md) | [YAML](recipes/timm-150-in1k_x5.yaml) | [YAML](recipes/timm_150_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_150_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_150_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-200-in1k` | [0c520f5e8de7](https://huggingface.co/timm/repghostnet_200.in1k/blob/0c520f5e8de77f9bfedc23f2104c344b1d685530/README.md) | [YAML](recipes/timm-200-in1k_x5.yaml) | [YAML](recipes/timm_200_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_200_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_200_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## Directory structure

```text
conversion/
├── converted.json  # Pinned checkpoints and X5 exports
├── converted_targets_20261103.json  # S-series build records
├── recipes/  # Board-specific timm configurations
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── RepGhost_100.yaml  # Configuration
├── RepGhost_111.yaml  # Configuration
├── RepGhost_130.yaml  # Configuration
├── RepGhost_150.yaml  # Configuration
└── RepGhost_200.yaml  # Configuration
```

<a id="toolchain-targets"></a>
## Toolchain and targets

The following export, calibration and compile examples use the X5 base configurations. For `timm-` models, see [X5 and S-series recipes](#timm-conversion).

Five YAML configurations target X5 `march: bayes-e`. Record the OE version used for compilation.

| Variant | Config | Required ONNX | Published filename |
| --- | --- | --- | --- |
| `100` | `RepGhost_100.yaml` | `./repghostnet_100.onnx` | `RepGhost_100_224x224_nv12.bin` |
| `111` | `RepGhost_111.yaml` | `./repghostnet_111.onnx` | `RepGhost_111_224x224_nv12.bin` |
| `130` | `RepGhost_130.yaml` | `./repghostnet_130.onnx` | `RepGhost_130_224x224_nv12.bin` |
| `150` | `RepGhost_150.yaml` | `./repghostnet_150.onnx` | `RepGhost_150_224x224_nv12.bin` |
| `200` | `RepGhost_200.yaml` | `./repghostnet_200.onnx` | `RepGhost_200_224x224_nv12.bin` |

[Download the OE Docker image](https://forum.d-robotics.cc/t/topic/35229)

<a id="export"></a>
## ONNX export

Use the ONNX export example below. Prepare the matching variant ONNX with RGB NCHW input (nominal 1×3×224×224); verify its real I/O first. YAML `input_shape` and `input_name` are empty, so they derive from the graph rather than constraining it to 224. Place the graph beside its YAML as listed above.

### ONNX export example

Run this example in the x86 export environment with PyTorch installed. The simplification step also requires `onnxsim`. Match the exported filename to `onnx_model` in the selected YAML.

Install the export dependencies in your PyTorch environment.

```shell
pip install timm onnx
```

The following command fetches MobileOne for a comparison model. The RepGhost export below uses `timm.models.repghost`:

```shell
git clone https://github.com/apple/ml-mobileone.git
```

Model transformation takes repghostnet_100 as an example, and the other four variants are the same:

```Python
import torch
import torch.onnx
import onnx
from onnxsim import simplify
from timm.models import create_model

from timm.models.repghost import repghostnet_100, repghostnet_111, repghostnet_130, repghostnet_150, repghostnet_200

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
    model = create_model('repghostnet_100', pretrained=True)
    model.eval()

    # print the model structure

    dummy_input = torch.randn(1, 3, 224, 224, device="cpu")
    onnx_file_path = "repghostnet_100.onnx"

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
        simplified_onnx_file_path = "repghostnet_100.onnx"
        onnx.save(model_simp, simplified_onnx_file_path)
        print(f"Simplified model saved to {simplified_onnx_file_path}")
    else:
        print("Simplified model is invalid!")

    onnx_model_path = simplified_onnx_file_path  # Replace with your ONNX model path
    total_params = count_parameters(onnx_model_path)
    print(f"Total number of parameters in the model: {total_params}")
```

<a id="calibration"></a>
## Calibration

All configs use `./calibration_data_rgb_f32`, `cal_data_type: float32`, calibration `default`, RGB/NCHW training input and runtime NV12. Mean: 123.675/116.28/103.53; scale: 0.01712475/0.017507/0.01742919. Select calibration images and generate RGB float data that matches the graph and YAML normalization. This directory does not include a calibration preprocessing script or dataset.

<a id="compile"></a>
## Compile

In the OE environment, after the ONNX graph and RGB float32 calibration
data are prepared, start from the repository root. Example for 100:

```bash
cd samples/vision/repghost/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./repghostnet_100.onnx
hb_mapper makertbin --model-type onnx --config RepGhost_100.yaml
```

Every config writes working_dir `RepGhost_224x224_nv12` with output prefix `RepGhost_224x224_nv12` (no variant). Expected bin: `RepGhost_224x224_nv12/RepGhost_224x224_nv12.bin`. Run variants in separate workspaces or preserve each output before the next build. Source compiler options are latency/O3 with dump_calibration_data; there is no safe concurrent shared output directory.

<a id="timm-conversion"></a>
### Convert a pinned timm model

Use a new working directory for each model. From the repository root, replace the example paths with your image directory, checkpoint and working directory. The [shared conversion guide](../../../../utils/tools/classification_conversion/README.md) lists the export dependencies and SDK settings.

**Export and X5 compilation.** Prepare 200 images with Pillow bicubic resizing to a 256-pixel short edge and a centered 224×224 crop. X5 uses raw RGB float32 NCHW bytes. The mapper applies the checkpoint normalization once.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model repghostnet_100.in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/repghost/conversion/recipes/timm-100-in1k_x5.yaml /path/to/run/compile.yaml
# In the X5 OE container
cd /path/to/run
hb_mapper checker --model model.onnx --model-type onnx --march bayes-e
hb_mapper makertbin --model-type onnx --config compile.yaml
```

The exporter compares the PyTorch and ONNX outputs on a random input and a calibration image. Keep `model.onnx` and `model.export.json` together. X5 writes the `.bin` under `compiled/`.

**S100 / S100P / S600.** Reuse the exported graph and normalization from the same checkpoint. Run the next commands from the repository root. The S SDK reads normalized ONNX inputs as `.npy` files. The NV12 runtime still uses the mean and scale in the recipe.

```bash
mkdir -p /path/to/s-run/export
cp /path/to/run/model.onnx /path/to/s-run/export/model.onnx
cp samples/vision/repghost/conversion/recipes/timm_100_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --target s100 \
  --normalization-json /path/to/run/model.export.json \
  --output /path/to/s-run/calibration/normalized
```

Use S SDK 3.7.0 (hb_compile 3.5.3, HMCT 2.6.5, HBDK 4.7.5). For S100P or S600, switch both the YAML and `--target`. Build each target separately using its own PTQ, BC, full NodeInfo and OE reports.

Use the [staged compilation commands](../../../../utils/tools/classification_conversion/README.md) with the working directory mounted at `/work`. Copy `compile.yaml` to `ptq.yaml` and set its `working_dir` to `/work/ptq-output`. Set `working_dir` in `compile.yaml` to `/work/compiled`. Replace `MODEL` with the YAML output prefix.

The S-series recipes use INT16 activations and O1 optimization. Inspect the compiled `.hbm` with `hb_model_info` and check for separate NV12 planes and a float32 output of shape `[1,1000]`.

<a id="validation"></a>
## Post-conversion validation

Only after verifying 224 geometry, packed NV12, one F32 output squeezing to (1000,), and score semantics, run a rebuilt 100 artifact with the exact reference plus its separate path:

```bash
# cwd: repository root on X5
python3 samples/vision/repghost/runtime/python/main.py --target x5 \
  --asset-id x5:repghost:RepGhost_100_224x224_nv12.bin \
  --model-path samples/vision/repghost/conversion/RepGhost_224x224_nv12/RepGhost_224x224_nv12.bin \
  --test-img samples/vision/repghost/test_data/ibex.JPEG
```

Select the artifact's matching target and reference, then compare its outputs and dataset accuracy with the float model.

<a id="artifacts"></a>
## Artifacts

The per-variant published filenames are listed above and downloaded under `samples/vision/repghost/model/`. Compilation produces a common basename in its working directory. A verified build is identified by its selected variant; keep the compilation configuration and evaluation results with the model.

See the [model file table](../model/README.md#artifacts) for the deployment filename of each `timm-` variant and target.

<a id="known-gaps"></a>
## Additional preparation

- For each variant, select the matching PyTorch/timm checkpoint and record its revision and digest.
- Export a graph beside the corresponding YAML with RGB/NCHW input; inspect its actual input and output metadata because `input_shape` and `input_name` are empty.
- Prepare `./calibration_data_rgb_f32` with float32 RGB values, `cal_data_type: float32`, `calibration: default`, mean `123.675/116.28/103.53`, and scale `0.01712475/0.017507/0.01742919`.
- Build variants in separate workspaces because each YAML writes `RepGhost_224x224_nv12/RepGhost_224x224_nv12.bin`.
