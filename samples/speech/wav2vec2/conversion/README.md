English | [简体中文](README_cn.md)

# Wav2Vec2 Base 960h conversion for X5

<a id="source-model"></a>
## Source Model

Export the English PyTorch CTC checkpoint [facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156). The exporter pins revision `22aad52d435eb6dbaf354bdad9b0da84ce7d6156` for both configuration and weights. For offline use, pass `--checkpoint` with that snapshot's local directory.

<a id="directory"></a>
## Directory structure

- [onnx_export/export_wav2vec2_bpu.py](onnx_export/export_wav2vec2_bpu.py) — PyTorch to ONNX opset 11
- [generate_calibration_data.py](generate_calibration_data.py) — prepare float32 feature maps
- [wav2vec2_base.yaml](wav2vec2_base.yaml) — X5 graph and compiler settings

<a id="toolchain-targets"></a>
## Toolchain & Targets

| Target | march | OpenExplorer | Config |
| --- | --- | --- | --- |
| `x5` | `bayes-e` | X5 CPU 1.2.8 | `wav2vec2_base.yaml` |

Build the [companion image at 649dcca](https://github.com/Lwen1243/RDK_x5_asr_docker/blob/649dcca75e9fbeb33b32709d3d0a1635d2c219f9/README.md) for Linux amd64. Its base is `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8`. It installs no apt or pip packages. It adds `prepare_asr.py` and `compile_asr.py` under `/opt/rdk-x5-asr/` and exposes `x5-asr-prepare` and `x5-asr-compile`. Both use the existing NumPy, ONNX and PyYAML. The compiler still calls the original `hb_mapper makertbin`.

The wrapper promotes constant-kernel Conv1D operations to height-one Conv2D, rewrites variance normalization using reciprocal square roots, keeps normalization in floating point and requests INT16 activations where supported. It can convert calibration `.npy` files to raw tensors. A matching `.bin` takes precedence.

The YAML's `asr_parameters.float_node_prefixes` selects `/model/wav2vec2/feature_extractor/` for floating-point CPU execution. The wrapper expresses GELU with the error function. Linear projections and the CTC head can run on the BPU. Check the node prefix again after changing exporters.

<a id="export"></a>
## Export (ONNX)

Start in the repository root in a separate Python 3.10 host environment. Keep the export packages outside the compiler environment.

```bash
cd samples/speech/wav2vec2/conversion
python3 -m pip install -r onnx_export/requirements.txt \
  torch==2.12.0 transformers==5.12.1 onnx==1.21.0 onnxruntime==1.23.2
python3 onnx_export/export_wav2vec2_bpu.py
```

The reference host environment uses PyTorch 2.12.0, Transformers 5.12.1 and ONNX 1.21.0. `../model/wav2vec2_base.onnx` takes `input` float32 `[1, 65535]` and returns `output` `[1, 204, 32]`. Keep the default sample count for this binding.

<a id="calibration"></a>
## Calibration

Place 20 representative speech WAV files under `$HOME/asr-calibration/`. Reserve the test audio for validation. From `samples/speech/wav2vec2/conversion/` start with an empty `../cal_data/` directory.

```bash
python3 generate_calibration_data.py --audio-dir "$HOME/asr-calibration" \
  --num-samples 20 --output-dir ../cal_data
```

Each file contains 262,140 bytes of headerless float32 audio. Calibration and inference both resample to 16 kHz mono, zero-pad or trim to the ONNX length, then normalize the entire window.

<a id="compile"></a>
## Compile

Mount the checkout as documented in the companion repository and run inside the ASR image from `samples/speech/wav2vec2/conversion/`. The recipe uses NHWC float32 feature maps, `max` calibration, `preprocess_on: False`, `latency` mode and `O1`.

```bash
x5-asr-compile wav2vec2_base.yaml
hb_model_info wav2vec2_base_960h_1x65535_x5/wav2vec2_base_960h_1x65535_x5.bin
cp wav2vec2_base_960h_1x65535_x5/wav2vec2_base_960h_1x65535_x5.bin ../model/
```

Confirm `bayes-e` and inspect CPU/BPU placement in the compilation log.

<a id="validation"></a>
## Run the Converted Model

Copy the [runtime files](../model/README.md) below to X5. From the board checkout root, expect `Transcription: THE TRAIN IS COMING`.

```bash
cd samples/speech/wav2vec2
python3 runtime/python/main.py --target x5
```

For a numerical comparison, run the first command on the host from the sample directory. Copy `test_data/float_logits.npz` to the same location on X5 and run the second command there.

```bash
python3 runtime/python/compare_accuracy.py --float-onnx model/wav2vec2_base.onnx \
  --save-float-logits test_data/float_logits.npz
python3 runtime/python/compare_accuracy.py --target x5 --float-logits test_data/float_logits.npz \
  --bin-model model/wav2vec2_base_960h_1x65535_x5.bin
```

On the bundled WAV, the 2026-12-16 X5 run produced cosine similarity 0.987852 for the 204 × 32 logits, 98.53% frame argmax agreement and identical decoded text.

<a id="artifacts"></a>
## Artifacts

| File | Target | Path from conversion/ |
| --- | --- | --- |
| `wav2vec2_base_960h_1x65535_x5.bin` | X5 | `../model/wav2vec2_base_960h_1x65535_x5.bin` |
| `vocab.json` | Vocabulary | `../model/vocab.json` |

<a id="known-gaps"></a>
## Additional Preparation

Use your own recordings for calibration. The [original verification](https://github.com/Lwen1243/RDK_x5_asr_docker/blob/649dcca75e9fbeb33b32709d3d0a1635d2c219f9/README.md#本机验证) used 20 inputs. Those calibration files are external. Different speech or exporter versions may change the graph, binary digest and accuracy.
