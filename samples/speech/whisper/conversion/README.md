English | [简体中文](README_cn.md)

# Whisper Tiny conversion for X5

<a id="source-model"></a>
## Source Model

Use the multilingual `tiny` PyTorch checkpoint from [OpenAI Whisper](https://github.com/openai/whisper#available-models-and-languages). The `openai-whisper` 20231117 loader resolves and verifies its weights. For an offline export add `--checkpoint /path/to/tiny.pt`. The English-only `tiny.en` vocabulary is incompatible.

<a id="directory"></a>
## Directory structure

- [onnx_export/export_whisper_bpu.py](onnx_export/export_whisper_bpu.py) — PyTorch to ONNX opset 11
- [generate_calibration_data.py](generate_calibration_data.py) — prepare float32 feature maps
- [whisper_encoder_tiny.yaml](whisper_encoder_tiny.yaml) — X5 graph and compiler settings

<a id="toolchain-targets"></a>
## Toolchain & Targets

| Target | march | OpenExplorer | Config |
| --- | --- | --- | --- |
| `x5` | `bayes-e` | X5 CPU 1.2.8 | `whisper_encoder_tiny.yaml` |

Build the [companion image at 649dcca](https://github.com/Lwen1243/RDK_x5_asr_docker/blob/649dcca75e9fbeb33b32709d3d0a1635d2c219f9/README.md) for Linux amd64. Its base is `openexplorer/ai_toolchain_ubuntu_20_x5_cpu:v1.2.8`. It installs no apt or pip packages. It adds `prepare_asr.py` and `compile_asr.py` under `/opt/rdk-x5-asr/` and exposes `x5-asr-prepare` and `x5-asr-compile`. Both use the existing NumPy, ONNX and PyYAML. The compiler still calls the original `hb_mapper makertbin`.

The wrapper promotes constant-kernel Conv1D operations to height-one Conv2D, rewrites variance normalization using reciprocal square roots, keeps normalization in floating point and requests INT16 activations where supported. It can convert calibration `.npy` files to raw tensors. A matching `.bin` takes precedence.

Only the encoder goes through Mapper. Its temporal convolutions and projections can use the BPU while normalization and attention scores use the CPU. The dynamic decoder runs directly in ONNX Runtime CPU.

<a id="export"></a>
## Export (ONNX)

Start in the repository root in a separate Python 3.10 host environment. Keep the export packages outside the compiler environment.

```bash
cd samples/speech/whisper/conversion
python3 -m pip install torch==2.12.0 openai-whisper==20231117 onnx==1.21.0 \
  onnxsim==0.6.5 onnxruntime==1.23.2 numpy==2.2.6 scipy==1.15.3 soundfile
python3 onnx_export/export_whisper_bpu.py --model-type tiny
```

`../model/whisper_encoder_tiny.onnx` maps float32 `x` `[1, 80, 3000, 1]` to `[1, 1500, 384]`. `../model/whisper_decoder_tiny.onnx` maps `audio` of that shape and int64 `tokens` `[1, T]` to `out` `[1, T, 51865]`. The export also copies `../model/multilingual.tiktoken`.

<a id="calibration"></a>
## Calibration

Place 45 representative speech WAV files under `$HOME/asr-calibration/`. Reserve the test audio for validation. From `samples/speech/whisper/conversion/` start with an empty `../cal_data/` directory.

```bash
python3 generate_calibration_data.py --audio-dir "$HOME/asr-calibration" \
  --num-samples 45 --output-dir ../cal_data
```

Each file contains 960,000 bytes of headerless float32 log-Mel features. Calibration and inference share the 16 kHz frontend, 30 s window and generated 80 × 201 filters. A custom filterbank must be passed to both commands.

<a id="compile"></a>
## Compile

Mount the checkout as documented in the companion repository and run inside the ASR image from `samples/speech/whisper/conversion/`. The recipe uses NHWC float32 feature maps, `max` calibration, `preprocess_on: False`, `latency` mode and `O1`.

```bash
x5-asr-compile whisper_encoder_tiny.yaml
hb_model_info whisper_encoder_tiny_80x3000_x5/whisper_encoder_tiny_80x3000_x5.bin
cp whisper_encoder_tiny_80x3000_x5/whisper_encoder_tiny_80x3000_x5.bin ../model/
```

Confirm `bayes-e` and inspect CPU/BPU placement in the compilation log.

<a id="validation"></a>
## Run the Converted Model

Copy the [runtime files](../model/README.md) below to X5. From the board checkout root, expect `Transcription: Please open the window.`.

```bash
cd samples/speech/whisper
python3 runtime/python/main.py --target x5
```

<a id="artifacts"></a>
## Artifacts

| File | Target | Path from conversion/ |
| --- | --- | --- |
| `whisper_encoder_tiny_80x3000_x5.bin` | X5 | `../model/whisper_encoder_tiny_80x3000_x5.bin` |
| `whisper_decoder_tiny.onnx` | X5 CPU | `../model/whisper_decoder_tiny.onnx` |
| `multilingual.tiktoken` | Vocabulary | `../model/multilingual.tiktoken` |

<a id="known-gaps"></a>
## Additional Preparation

Use your own recordings for calibration. The [original verification](https://github.com/Lwen1243/RDK_x5_asr_docker/blob/649dcca75e9fbeb33b32709d3d0a1635d2c219f9/README.md#本机验证) used 45 inputs. Those calibration files are external. Different speech or exporter versions may change the graph, binary digest and accuracy.
