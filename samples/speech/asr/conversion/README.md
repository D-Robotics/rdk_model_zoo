English | [简体中文](README_cn.md)

# ASR model conversion

<a id="source-model"></a>
## Source model
<a id="mandarin-xlsr53-complete-fp32-export"></a>
Mandarin `xlsr53-zh3503-30k-mask-r02` uses [jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn](https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn/tree/99ccb2737be22b8bb50dcfcc39ad4d567fb90cfd) at revision `99ccb2737be22b8bb50dcfcc39ad4d567fb90cfd`. See the [Apache-2.0 notice](NOTICE-public-20261105.md).

The SHA-256 of `pytorch_model.bin` is `de031fd4b29e0c0667e5346450fadfe1326c89936b888b59c4ede608db763ee4`. The exporter loads the checkpoint strictly and freezes positional weight normalization while checking exact equality of the effective trained weights.

The single-input S100/S600 `asr.hbm` files use a fixed vocabulary. Their precise source checkpoints are unknown. See the [model guide](../model/README.md) for these artifacts and the separate conversion requirements below.

<a id="directory"></a>
## Directory structure

```text
conversion/
├── prepare_public.py
├── export_public.py
├── recipes/asr-public-s100-20261105.yaml
├── converted_targets_20261105.json
├── LICENSE-public-20261105.txt
├── NOTICE-public-20261105.md
├── README.md  # English instructions
└── README_cn.md  # Chinese instructions
```

<a id="toolchain-targets"></a>
## Toolchain and targets
**XLSR53** targets S100 `nash-e` only. Use the conversion server’s CPU environment with Torch 2.8.0, Transformers 4.51.3, ONNX 1.17.0 and ONNX Runtime 1.19.2. Keep source model files on that server.

The compiler image uses HBDK 4.7.5, HMCT 2.6.5 and hb_compile 3.5.3. The [conversion record](converted_targets_20261105.json) identifies the image, full SDK configuration, recipe, installed CPU reference checks, reader checks, original OE and observed HBM interface. S100P and S600 require separate conversion and validation.

**`asr.hbm`**

The active manifest publishes separate S100 and S600 HBM files. Use the OE/compiler release and target configuration matching each artifact, and record the versions used. Do not treat S100P as S100, or rename one HBM to target another board.

<a id="export"></a>
## Export
**XLSR53** uses the following commands from the repository root on the conversion server. Prepare the calibration inputs first, then export the FP32 ONNX graph with its dynamic padding mask and all `[1,93,3503]` raw CTC logits.

```bash
python -m samples.speech.asr.conversion.prepare_public \
  --source-dir /server/source/wav2vec2-xlsr53-zh \
  --source-manifest /server/frozen-minds14-zh50/manifest.json \
  --output /server/new-run/calibration
python -m samples.speech.asr.conversion.export_public \
  --source-dir /server/source/wav2vec2-xlsr53-zh \
  --calibration-manifest /server/new-run/calibration/calibration-manifest.json \
  --output /server/new-run/export
```

**`asr.hbm`**

Export takes the exact checkpoint and architecture/configuration, vocabulary/token ordering, preprocessing settings, exporter versions and ONNX opset as its inputs. Expected runtime input is float32 `[1,30000]`; expected output is `[1,T,3503]` logits. `T` is observed from the actual export/model, not taken from an unrelated Wav2Vec2 model. Text comparison requires blank ID 0 and the pinned vocabulary.

<a id="calibration"></a>
## Calibration
**XLSR53** uses 50 frozen 16 kHz mono float32 WAV recordings. Each source manifest record contains `wav_path`, `wav_sha256`, `start_sample` and `valid_samples`. Offsets and lengths refer to the resampled 16 kHz domain.

- Normalize valid samples using `variance + 1e-7`, then zero-pad to 30000 samples. Both `waveform` and the binary `attention_mask` are float32 `[1,30000]`. The graph casts the mask to int64.
- `prepare_public` checks both inputs byte for byte against the pinned upstream feature extractor and saves them under `inputs/waveform` and `inputs/attention_mask`.
- Prepare eight independent WAV windows with `prepare_public --purpose validation` in a separate output directory. For full validation, pass that directory’s `calibration-manifest.json` to the export command above via `--validation-manifest`.

**`asr.hbm`**

Prepare a calibration set with a recorded dataset/license/split. Calibration data follows the runtime's 16 kHz mono, independent-window, variance-plus-1e-5, normalize-before-padding contract. The bundled short recording is a functional example, not a representative calibration or accuracy dataset. Record the resampler choice and final-chunk handling.

<a id="compile"></a>
## Compile
**XLSR53** requires the pinned SDK image. From the work directory containing `export/model.onnx`, follow these steps.

1. Generate a full template with `hb_config_generator -f -m export/model.onnx --march nash-e`.
2. Apply the [S100 recipe](recipes/asr-public-s100-20261105.yaml). Set `onnx_model`, `working_dir` and `cal_data_dir` to this export, build directory and the two calibration directories in input order.
3. Run `hb_compile -c config.yaml`. Check that the reader consumes all 50 normalized float32 inputs without compiler preprocessing. Activation calibration uses INT16 with max percentile 0.9999, O1, one core and two compiler jobs. See OE for actual mixed precisions and CPU paths.

**`asr.hbm`**

Compile with the matching target recipe in the OE environment. Inspect compiler input/output properties and record all model/config/data/toolchain hashes with the run. Integer output requires actual SCALE metadata supported by the runtime; read the scale values from the SDK metadata.

<a id="validation"></a>
## Validation
**XLSR53** FP32 comparisons cover the 50 calibration inputs, eight independent real windows and a seed-0 random input. Compare against source and installed SDK CPU outputs, checking exact shapes and dtypes and every raw logit for finiteness and tolerance. Check padding boundaries separately.

This variant uses `atol=0.002, rtol=0.001` (2026-11-05, Workbench guide v2.21 section 11.14). Workbench retains the earlier failures at `atol=0.0001`. Greedy CTC text agreement is an additional check. Measure dataset CER separately.

The [conversion record](converted_targets_20261105.json) documents the conversion and host checks. Board smoke, dataset accuracy, Runtime 1/2 and C++ 1/2 measurements remain unavailable for the masked model. OE cosine values and compiler estimates serve only as diagnostics.

**`asr.hbm`**

Validate source and exported logits on the same prepared waveform; then compare compiled-model logits under their actual quantization metadata. Report numeric tolerances and decoding mode separately. CTC and legacy text differ even for identical logits. Dataset CER needs labeled transcripts and a declared text normalization policy.

<a id="artifacts"></a>
## Artifacts
<a id="accepted-s100-conversion-and-native-runtime"></a>
**XLSR53** uses a separate downloader and Python entry point. From the repository root, run the first command to download and verify the published S100 artifact SHA-256. Run the second on S100 with the actual model, audio and fresh output paths.

```bash
python3 -m utils.py_utils.converted_featuremap --sample asr --target s100 --variant xlsr53-zh3503-30k-mask-r02 --asset-id s:asr:s100/asr_xlsr53_zh3503_30k_mask_int16_cpuptq_o1_20261105_nashe.hbm
python3 -m samples.speech.asr.runtime.python.public --target s100 --variant xlsr53-zh3503-30k-mask-r02 --asset-id s:asr:s100/asr_xlsr53_zh3503_30k_mask_int16_cpuptq_o1_20261105_nashe.hbm --model-path /path/to/asr_xlsr53_zh3503_30k_mask_int16_cpuptq_o1_20261105_nashe.hbm --audio-file /path/to/input.wav --output-dir /path/to/new/transcript
```

- Add `--dry-run` to resolve metadata without a model or board SDK. Board execution verifies hardware, artifact, model name and the name, shape and dtype of every input and output.
- Use `--backend source-onnx --source-onnx /server/exact/export/model.onnx` for the CPU reference. It verifies the source graph SHA-256 and executes only the ONNX graph.
- The runtime reads bounded blocks, mixes channels and uses SciPy `resample_poly` to resample independent windows to 16 kHz, up to 30000 samples each. It supplies normalized waveform and mask, retains all 93 × 3503 raw logits and greedily decodes valid frames only, using CTC and the complete pinned vocabulary.
- A tail shorter than a convolution receptive field still counts toward the source length in `transcript.json`. Windows have no overlap or language model. Raw arrays stay under `raw/` on the executing machine.

**`asr.hbm`**

A complete conversion handoff should contain checkpoint identity/license, ONNX and hash, ordered vocabulary/hash, frontend configuration, calibration manifest, per-target compiler configuration/logs, HBM/hash and validation report.

<a id="known-gaps"></a>
## Additional preparation
For the single-input `asr.hbm`, obtain the checkpoint/export recipe, calibration corpus, compiler versions/configs and source/export/HBM validation as external inputs; this directory provides none of them. Use the published HBM with the inference workflow documented in the model guide.
