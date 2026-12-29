English | [简体中文](README_cn.md)

# HGNetV2 conversion

<a id="source-model"></a>
## Source model

Five export scripts load `timm` pretrained PP-HGNetV2 weights
(`hgnetv2_b0.ssld_stage2_ft_in1k` … `hgnetv2_b4.ssld_stage2_ft_in1k`).
The delivered scripts name torch 1.13 and OE Docker v1.2.8; script comments
name `hb_mapper` 1.24.3 and opset 11. timm and weight revisions are not
pinned. The first run downloads the weights from Hugging Face; inference
itself never runs an export.

| Variant | timm model id | Output `.bin` |
| --- | --- | --- |
| b0 | `hgnetv2_b0.ssld_stage2_ft_in1k` | `hgnetv2_b0_224x224_nv12.bin` |
| b1 | `hgnetv2_b1.ssld_stage2_ft_in1k` | `hgnetv2_b1_224x224_nv12.bin` |
| b2 | `hgnetv2_b2.ssld_stage2_ft_in1k` | `hgnetv2_b2_224x224_nv12.bin` |
| b3 | `hgnetv2_b3.ssld_stage2_ft_in1k` | `hgnetv2_b3_224x224_nv12.bin` |
| b4 | `hgnetv2_b4.ssld_stage2_ft_in1k` | `hgnetv2_b4_224x224_nv12.bin` |

### Pinned timm checkpoints and recipes

For a `timm-` variant, follow the [timm conversion steps](#timm-conversion). Download `model.safetensors` from the selected revision and verify its SHA-256 against [converted.json](converted.json). The other X5 variants use the base configurations in this directory.

For S-series variants, append `-s-int16-o1-20261103` to the X5 variant name and use the YAML for the target board. See [S-series model records](converted_targets_20261103.json) for ONNX, calibration, compiler and output hashes.

| X5 variant | Checkpoint revision | X5 | S100 | S100P | S600 |
| --- | --- | --- | --- | --- | --- |
| `timm-b0-ssld-stage2-ft-in1k` | [9e0a904b210d](https://huggingface.co/timm/hgnetv2_b0.ssld_stage2_ft_in1k/blob/9e0a904b210d65e4fcd6582f8ca6e0921fac2650/README.md) | [YAML](recipes/timm-b0-ssld-stage2-ft-in1k_x5.yaml) | [YAML](recipes/timm_b0_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b0_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b0_ssld_stage2_ft_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b1-ssld-stage2-ft-in1k` | [ec7014d7f1d0](https://huggingface.co/timm/hgnetv2_b1.ssld_stage2_ft_in1k/blob/ec7014d7f1d0dd1ea2bf3012bc51dc95c5919fd2/README.md) | [YAML](recipes/timm-b1-ssld-stage2-ft-in1k_x5.yaml) | [YAML](recipes/timm_b1_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b1_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b1_ssld_stage2_ft_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b2-ssld-stage2-ft-in1k` | [7a3092bc8711](https://huggingface.co/timm/hgnetv2_b2.ssld_stage2_ft_in1k/blob/7a3092bc87118c7974bb9000b1eb6d9c560f8f75/README.md) | [YAML](recipes/timm-b2-ssld-stage2-ft-in1k_x5.yaml) | [YAML](recipes/timm_b2_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b2_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b2_ssld_stage2_ft_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b3-ssld-stage2-ft-in1k` | [1aac877b3ea5](https://huggingface.co/timm/hgnetv2_b3.ssld_stage2_ft_in1k/blob/1aac877b3ea55ab0f06d57cad9889d1e601bd472/README.md) | [YAML](recipes/timm-b3-ssld-stage2-ft-in1k_x5.yaml) | [YAML](recipes/timm_b3_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b3_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b3_ssld_stage2_ft_in1k_s_int16_o1_20261103_s600_model.yaml) |
| `timm-b4-ssld-stage2-ft-in1k` | [3c808d9d9d98](https://huggingface.co/timm/hgnetv2_b4.ssld_stage2_ft_in1k/blob/3c808d9d9d9873ed5e37b00509ba2a4882e816e8/README.md) | [YAML](recipes/timm-b4-ssld-stage2-ft-in1k_x5.yaml) | [YAML](recipes/timm_b4_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml) | [YAML](recipes/timm_b4_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100p_model.yaml) | [YAML](recipes/timm_b4_ssld_stage2_ft_in1k_s_int16_o1_20261103_s600_model.yaml) |

<a id="directory"></a>
## Directory structure

```text
conversion/
├── converted.json  # Pinned checkpoints and X5 exports
├── converted_targets_20261103.json  # S-series build records
├── recipes/  # Board-specific timm configurations
├── onnx_export/  # Files for onnx_export
├── README.md  # English instructions
├── README_cn.md  # Chinese instructions
├── hgnetv2_b0.yaml  # Configuration
├── hgnetv2_b1.yaml  # Configuration
├── hgnetv2_b2.yaml  # Configuration
├── hgnetv2_b3.yaml  # Configuration
└── hgnetv2_b4.yaml  # Configuration
```

<a id="toolchain-targets"></a>
## Toolchain and targets

The following export, calibration and compile examples use the X5 base configurations. For `timm-` models, see [X5 and S-series recipes](#timm-conversion).

Run X5 model conversion on an x86 Linux host (march `bayes-e`). Install the RDK X5 OpenExplorer toolchain **1.2.8**:

```bash
# download and load the offline Docker image
wget https://d-robotics-aitoolchain.oss-cn-beijing.aliyuncs.com/oe_x5/1.2.8/docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
docker load -i docker_openexplorer_ubuntu_20_x5_cpu_v1.2.8.tar.gz
```

Alternatively, obtain the offline Docker image from the D-Robotics
developer forum
([topic 35229](https://forum.d-robotics.cc/t/topic/35229)). Start the
container with the repository mounted so the workspace is shared:

```bash
# replace /path/to/rdk_model_zoo with your checkout path
docker run -it --rm \
  -v /path/to/rdk_model_zoo:/data \
  openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8 /bin/bash
```

Install the export dependency inside the container (or any Python 3
environment with PyTorch ≥ 1.13): `pip install timm`. If the environment
has restricted network access, set a Hugging Face mirror before launching
the exporters: `export HF_ENDPOINT=https://hf-mirror.com`.

| YAML | ONNX path (conversion cwd) | Output path |
| --- | --- | --- |
| `hgnetv2_b0.yaml` | `./onnx_export/hgnetv2_b0.onnx` | `hgnetv2_b0_224x224_nv12/hgnetv2_b0_224x224_nv12.bin` |
| `hgnetv2_b1.yaml` | `./onnx_export/hgnetv2_b1.onnx` | `hgnetv2_b1_224x224_nv12/hgnetv2_b1_224x224_nv12.bin` |
| `hgnetv2_b2.yaml` | `./onnx_export/hgnetv2_b2.onnx` | `hgnetv2_b2_224x224_nv12/hgnetv2_b2_224x224_nv12.bin` |
| `hgnetv2_b3.yaml` | `./onnx_export/hgnetv2_b3.onnx` | `hgnetv2_b3_224x224_nv12/hgnetv2_b3_224x224_nv12.bin` |
| `hgnetv2_b4.yaml` | `./onnx_export/hgnetv2_b4.onnx` | `hgnetv2_b4_224x224_nv12/hgnetv2_b4_224x224_nv12.bin` |

<a id="export"></a>
## ONNX export

Run the per-variant exporter inside the OE/PyTorch environment. Run from
`onnx_export/` so the outputs match the YAML paths; replace `b0` with
`b1`/`b2`/`b3`/`b4` for the other variants. The scripts use input name
`input`, output name `output`, shape 1×3×224×224 and opset 11.

```bash
# cwd: repository root
cd samples/vision/hgnetv2/conversion/onnx_export
python3 export_hgnetv2_b0_bpu.py
# output: hgnetv2_b0.onnx in this directory
```

<a id="calibration"></a>
## Calibration

`hb_mapper` needs 20–50 representative ImageNet-style images for INT8
calibration. The YAML files set `cal_data_dir: '../cal_data'`,
`cal_data_type: float32` and `preprocess_on: true` — the loader applies
the YAML normalization (training input RGB/NCHW, mean
`123.675/116.28/103.53`, scale `0.01712475/0.017507/0.01742919`) to the
JPEGs itself. No preparation script is included; create the folder next to
`conversion/` and fill it yourself:

```bash
# cwd: samples/vision/hgnetv2/conversion
mkdir -p ../cal_data
# copy 20-50 JPEG images sampled from the ImageNet validation set
```

<a id="compile"></a>
## Compile

In the OE environment, after the ONNX graph and calibration data are
prepared:

```bash
# cwd: repository root
cd samples/vision/hgnetv2/conversion
hb_mapper checker --model-type onnx --march bayes-e --model ./onnx_export/hgnetv2_b0.onnx
hb_mapper makertbin --model-type onnx --config hgnetv2_b0.yaml
```

The YAMLs keep `compile_mode: latency` / `optimize_level: O3`. The
resulting `hgnetv2_b0_224x224_nv12.bin` is written to
`hgnetv2_b0_224x224_nv12/`; move or symlink it into `../model/` so the
runtime sample can find it:

```bash
# cwd: samples/vision/hgnetv2/conversion
cp hgnetv2_b0_224x224_nv12/hgnetv2_b0_224x224_nv12.bin ../model/
```

Output basenames match the published filenames.

To compile another exported variant, set `VARIANT` to its YAML suffix:

```bash
export VARIANT=b0
hb_mapper makertbin --model-type onnx --config hgnetv2_${VARIANT}.yaml
```

<a id="timm-conversion"></a>
### Convert a pinned timm model

Use a new working directory for each model. From the repository root, replace the example paths with your image directory, checkpoint and working directory. The [shared conversion guide](../../../../utils/tools/classification_conversion/README.md) lists the export dependencies and SDK settings.

**Export and X5 compilation.** Prepare 200 images with Pillow bicubic resizing to a 256-pixel short edge and a centered 224×224 crop. X5 uses raw RGB float32 NCHW bytes. The mapper applies the checkpoint normalization once.

```bash
python3 utils/tools/classification_conversion/prepare_calibration.py \
  --images /path/to/frozen/images --count 200 --output /path/to/run/calibration_rgb_f32
python3 utils/tools/classification_conversion/export.py --model hgnetv2_b0.ssld_stage2_ft_in1k \
  --checkpoint /path/to/pinned/model.safetensors \
  --calibration-sample /path/to/run/calibration_rgb_f32/0000.rgb \
  --output /path/to/run/model.onnx
cp samples/vision/hgnetv2/conversion/recipes/timm-b0-ssld-stage2-ft-in1k_x5.yaml /path/to/run/compile.yaml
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
cp samples/vision/hgnetv2/conversion/recipes/timm_b0_ssld_stage2_ft_in1k_s_int16_o1_20261103_s100_model.yaml /path/to/s-run/compile.yaml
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

The runtime protocol is 224×224 packed NV12 input and one F32 output
squeezing to 1000 scores. A rebuilt model can be selected with the exact
contract reference and an external path. The functional check with the published
artifact:

```bash
# cwd: repository root on X5
bash samples/vision/hgnetv2/model/download.sh x5 b0
python3 samples/vision/hgnetv2/runtime/python/main.py --target x5 --variant b0
```

<a id="artifacts"></a>
## Artifacts

Published artifacts and landing paths: [model preparation](../model/README.md#artifacts).

See the [model file table](../model/README.md#artifacts) for the deployment filename of each `timm-` variant and target.

<a id="known-gaps"></a>
## Additional preparation

- The export scripts fetch `hgnetv2_b*.ssld_stage2_ft_in1k` at run time.
- Record the timm version and weight hashes used for a build.
- Prepare the 20–50 ImageNet-style JPEGs for calibration, then run the per-artifact YAML and compile commands above.
- Keep each published output name and target paired with its configuration.
