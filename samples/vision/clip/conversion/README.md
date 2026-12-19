English | [简体中文](README_cn.md)

# Conversion — CLIP

<a id="source-model"></a>
## Source Model

The published pair has an X5 BPU image encoder (`img_encoder.bin`) and a CPU ONNX text encoder (`text_encoder.onnx`). No upstream checkpoint version, export script, conversion YAML, or calibration dataset is included. The original CLIP BPE vocabulary and model protocol are preserved.

<a id="directory"></a>
## Directory structure

```text
conversion/
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="toolchain-targets"></a>
## Toolchain & Targets

Regenerating the image `.bin` requires an OpenExplorer Docker or corresponding OE package compilation environment. No compiler version, `march` configuration, text ONNX export version, or target-specific YAML is recorded. The published target is X5 only.

| Target | march | OE version | Config |
| --- | --- | --- | --- |
| x5 | not recorded | not recorded | no YAML included; use an OpenExplorer/OE package environment |

The D-Robotics developer forum carries an offline-image discussion at <https://forum.d-robotics.cc/t/topic/35229>.

<a id="export"></a>
## Export (ONNX)

The historical default pair has no matching source export recipe. The independent pinned ViT-B/32 workflow below exports both graphs. The text encoder remains the published ONNX asset and the image encoder remains the published `.bin`. Known deployed contracts are:

| Encoder | Input | Output |
| --- | --- | --- |
| Image BPU | float32 RGB NCHW `(1,3,224,224)` | float32 `(1,512)` |
| Text CPU ONNX | int32 tokens `(N,77)` | float32 `(N,512)` |

<a id="calibration"></a>
## Calibration

The historical default pair has no frozen calibration provenance. The independent workflow below prepares 200 real-image tensors with the native preprocessing.

<a id="compile"></a>
## Compile

The historical default pair has no matching conversion YAML. New per-target recipes are recorded with their converted profiles. The model downloader prepares the already published pair; it does not compile it.

<a id="validation"></a>
## Post-Conversion Validation

The validation path runs the published pair through `runtime/python/main.py`, computes cosine scores for the prompts, and writes a separate visualization; see the [Python runtime](../runtime/python/README.md) for the command.

<a id="artifacts"></a>
## Artifacts

| Artifact | Target | Lands at |
| --- | --- | --- |
| `img_encoder.bin` | x5 image BPU | `samples/vision/clip/model/` |
| `text_encoder.onnx` | x5 text CPU ONNX | `samples/vision/clip/model/` |

<a id="known-gaps"></a>
## Additional preparation

- The historical default pair has no matching source checkpoint or conversion provenance.
- The published `.bin` and `.onnx` files can be prepared from the manifest, but the conversion process cannot be reproduced from this sample.
- The historical default pair retains its unknown publisher hashes. New pairs require exact hashes for both files.

## License

Conversion documentation follows the repository [LICENSE](../../../../LICENSE), Apache-2.0. The published pair retains its publication provenance.

## Independent pinned ViT-B/32 export

The [upstream notice](UPSTREAM_NOTICE.md) fixes the official code, checkpoint,
BPE vocabulary and MIT license. Use the existing PyTorch 2.8.0 / ONNX 1.17.0 /
ONNX Runtime 1.19.2 export environment, with ftfy 6.3.1 and regex 2024.11.6
in an isolated dependency directory. No toolchain upgrade is required.

```bash
# Repository root; an exact upstream source checkout and 200 frozen photographs.
python3 samples/vision/clip/conversion/export_pair.py \
  --source-dir /path/to/CLIP-d05afc436d78f1c48dc0dbf8e5980a9d471f35f6 \
  --checkpoint /path/to/ViT-B-32.pt --images /path/to/frozen/images \
  --opset 17 --output /path/to/new-run/export
```

This strictly loads the official checkpoint into its eager source model. Both
encoder wrappers, both ONNX graphs, native BPE tokenization and cosine matching
must pass three real photographs and seed-0 data at atol 1e-4 / rtol 1e-3.
The report records all graph, source and producer identities. The text graph
has dynamic prompt batches, int32 [prompts,77] input and float32 [prompts,512]
output. The image graph takes float32 [1,3,224,224] RGB in [0,1] and includes
the official mean/std. Its calibration directory contains 200 independent
real-image `.npy` tensors; random inputs are validation-only.

Compile only the image graph in the matching S SDK. The CPU text ONNX remains
unchanged. Inspect the final HBM ABI and original full NodeInfo/OE before
registering a complete pair. Native `--variant` selection authenticates both
files before either runtime loads. A complete download contains the BPU image
model, CPU text ONNX, BPE/tokenizer, MIT notice, host matching evidence and
separate BPU conversion / CPU host reports. There is no measured pipeline
latency or board accuracy until independent board acceptance.

<!-- converted-all-20261103 -->

## Converted S profiles (2026-11-03)

Each target uses its own PTQ, BC, full NodeInfo and final OE. Internal INT16 settings do not determine the public ABI; these profiles bind the observed float32 outputs. Recipes and hashes are in [converted_targets_20261103.json](converted_targets_20261103.json).

- `s100 / vit-b32-native-int16-o1-20261103 / image`: [vit_b32_native_int16_o1_20261103_s100_image.yaml](recipes/vit_b32_native_int16_o1_20261103_s100_image.yaml)
- `s100 / vit-b32-native-int16-o1-20261103 / text`: [clip_vitb32_text_runtime_20261103.json](recipes/clip_vitb32_text_runtime_20261103.json)
- `s100p / vit-b32-native-int16-o1-20261103 / image`: [vit_b32_native_int16_o1_20261103_s100p_image.yaml](recipes/vit_b32_native_int16_o1_20261103_s100p_image.yaml)
- `s100p / vit-b32-native-int16-o1-20261103 / text`: [clip_vitb32_text_runtime_20261103.json](recipes/clip_vitb32_text_runtime_20261103.json)
- `s600 / vit-b32-native-int16-o1-20261103 / image`: [vit_b32_native_int16_o1_20261103_s600_image.yaml](recipes/vit_b32_native_int16_o1_20261103_s600_image.yaml)
- `s600 / vit-b32-native-int16-o1-20261103 / text`: [clip_vitb32_text_runtime_20261103.json](recipes/clip_vitb32_text_runtime_20261103.json)

The original float tolerances, real inputs and checkpoint identity are retained. Compiler estimates and first-calibration-input NodeInfo diagnostics are separate from dataset accuracy and board performance.

### DataComp B/32

Use the [Ultralytics DataComp archive](https://github.com/ultralytics/assets/releases/download/v8.4.0/clip_b32_datacomp.ts) and a new export directory. From the repository root with PyTorch, ONNX, ONNX Runtime, NumPy, OpenCV and the tokenizer requirements installed, run

```bash
python -m samples.vision.clip.conversion.export_datacomp \
  --source clip_b32_datacomp.ts --test-image samples/vision/clip/test_data/dog.jpg \
  --opset 17 --output datacomp-s
```

Select image opset 11 for X5. The image module includes the source RGB normalization. Feed RGB NCHW in [0,1], then L2-normalize its 512-element output on the CPU. Text stays at opset 17 on CPU, one 77-token int32 row per call. The check compares the TorchScript model promoted to float32 with ONNX on a real image, a seeded image and four prompts. Keep verification.json with the pair. The original OpenAI checkpoint and its published model selection remain separate.

Use `python -m samples.vision.clip.conversion.calibrate_datacomp --training ADEChallengeData2016/images/training --validation val2017 --output calibration/image` for a seed-42 selection of 200 distinct training photos excluding validation bytes. The experimental `recipes/datacomp_b32_*.yaml` profiles expect `export/image.onnx` and `calibration/image` under the compiler working directory. A recipe is not a board validation result.

### Float feature calibration on X5

The X5 hb_mapper reader expects headerless float32 input. Run from the repository root.

```bash
python3 -m utils.py_utils.x5_calibration npy_dir raw_dir --shape 1 3 224 224 --count 200 > raw-manifest.json
```

Mount only raw_dir at the recipe calibration path on X5. S100, S100P and S600
use the original NumPy directory. Keep the digest manifest outside both directories.

### MobileCLIP entry points

Use the verified Ultralytics TorchScript files in `mobileclip_sources.json`. The two paired profiles are `mobileclip2_s4` (256 pixels, bilinear) and `mobileclip2_l14` (224 pixels, bicubic). Both use the short side, a center crop, OpenAI RGB normalization and a 768-dimensional embedding. See the [OpenCLIP pretrained configuration](https://github.com/mlfoundations/open_clip/blob/main/src/open_clip/pretrained.py). The forward methods in `mobileclip_blt.ts` and `mobileclip2_b.ts` take text tokens and return 512-dimensional vectors. Keep those two files separate from the S4 and L14 galleries.

For the S4 and L14 image encoders, the opset 11 exporter implements scaled dot-product attention with matrix multiplication and a last-axis Softmax. It accepts unmasked inference with default scaling and zero dropout. Before saving the graph, the exporter compares the normalized embedding against TorchScript on the supplied image and its horizontal flip.

Run these commands from the repository root. Use opset 11 for the X5 image export and 17 for S-series images. The text encoder runs on CPU with opset 17. Select the same profile in calibration, evaluation and the C++ ranking command.

```bash
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip2_s4_image.ts --image test.jpg --output s4-image --opset 17
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip2_s4_text.ts --output s4-text
python3 -m samples.vision.clip.conversion.calibrate_datacomp --training train --validation val2017 --output calibration/image --profile mobileclip2_s4
python3 -m samples.vision.clip.evaluator.retrieval --annotation captions_val2017.json --images val2017 --image-model s4-image/image.onnx --text-model s4-text/text.onnx --profile mobileclip2_s4 --output s4-eval
clip_rank --profile mobileclip2_s4 model.hbm test.jpg texts.f32
```

Use the matching recipe in `recipes`. The gallery contains 25,014 unit vectors in caption-ID order as little-endian float32. The C++ timing includes image encoding and top-10 ranking against precomputed captions. It excludes text encoding.

### MobileCLIP-BLT

The traced forward accepts text only. To reconstruct the image encoder, put the [Apple source](https://github.com/apple/ml-mobileclip/tree/48faa0fea4b08d74188b3841771aca6ff2c92852) on PYTHONPATH with timm 1.0.15 and open-clip-torch 2.32.0. The exporter loads the complete state strictly into mobileclip_b and checks four text prompts against the trace. Use a dedicated 512-dimensional gallery. The mobileclip_blt profile uses OpenCV bilinear short-side resize, a 224 × 224 center crop and RGB values in [0, 1]. Use opset 11 for the X5 image graph.

```bash
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip_blt.ts --blt-image --image test.jpg --output blt-image --opset 17
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip_blt.ts --output blt-text
```

### MobileCLIP2-B

The Ultralytics `mobileclip2_b.ts` entry point encodes text only. To add the image branch, use the [Apple checkpoint](https://huggingface.co/apple/MobileCLIP2-B/tree/c61288acd0f82f59f99bc4b8691ba1c2c100597a) under its [license](https://huggingface.co/apple/MobileCLIP2-B/blob/c61288acd0f82f59f99bc4b8691ba1c2c100597a/LICENSE) and the Apple source and dependencies listed for BLT above. The exporter checks both file hashes, loads the Apple weights strictly and compares four normalized text embeddings with the Ultralytics trace before exporting the image branch.

Use `--profile mobileclip2_b` for calibration, retrieval and C++ ranking. Resize the short side to 224 pixels using bilinear interpolation, center crop to 224 × 224 and scale RGB to [0, 1]. Build a separate 512-dimensional text gallery. Use image opset 11 for X5 and 17 for S-series devices. The four `recipes/mobileclip2_b_*.yaml` files are conversion templates. Board results are tracked separately.

```bash
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip2_b.ts --mc2b-checkpoint mobileclip2_b.pt --image test.jpg --output mc2b-image --opset 17
python3 -m samples.vision.clip.conversion.export_mobileclip --source mobileclip2_b.ts --output mc2b-text
```
