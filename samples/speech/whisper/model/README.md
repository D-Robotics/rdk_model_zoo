English | [简体中文](README_cn.md)

# Whisper Tiny model files

<a id="artifacts"></a>
## Artifacts

| Artifact | Format | Target | Stage | Source |
| --- | --- | --- | --- | --- |
| `whisper_encoder_tiny_80x3000_x5.bin` | `.bin` | `x5` | Encoder | Manual compilation |
| `whisper_decoder_tiny.onnx` | `.onnx` | X5 CPU | Decoder | ONNX export |

<a id="directory"></a>
## Directory structure

This directory holds the local runtime files and these instructions. The X5 manifest lists manual preparation. No official prebuilt download is available yet.

<a id="preparation"></a>
## Preparation

1. Run the [export, calibration and compilation steps](../conversion/README.md) for Whisper Tiny. Keep the filenames below.
2. Copy the resulting files into `samples/speech/whisper/model/` on X5. Keep the rest of the checkout, including `utils/`.
3. Run the following command in this directory on the host and board. If the two sets of hashes differ, copy the affected files again before running inference.

```bash
sha256sum whisper_encoder_tiny_80x3000_x5.bin whisper_decoder_tiny.onnx multilingual.tiktoken
```

<a id="accompanying-files"></a>
## Accompanying Files

Export copies the required `multilingual.tiktoken` file (50,257 ranks). Use the multilingual Tiny checkpoint. The runtime generates the 80 × 201 Mel filterbank once at startup. A custom `--mel-filters-path` is optional.

<a id="local-paths"></a>
## Local Paths

- `--encoder-model-path` → `samples/speech/whisper/model/whisper_encoder_tiny_80x3000_x5.bin`
- `--decoder-model-path` → `samples/speech/whisper/model/whisper_decoder_tiny.onnx`
- `--vocab-path` → `samples/speech/whisper/model/multilingual.tiktoken`

<a id="formats-checksums"></a>
## Formats & Checksums

Publisher checksums are pending (`sha256: null (unknown)`). The values below identify the local files checked with `sha256sum` on X5 on 2026-12-16. Calibration inputs and tool versions can change rebuild hashes.

| File | Format | Local SHA-256 |
| --- | --- | --- |
| `whisper_encoder_tiny_80x3000_x5.bin` | `.bin` | `b2251e4d9838c28a891b121c8967c89ea1de1b9be3030a2833796e08cf34de5e` |
| `whisper_decoder_tiny.onnx` | `.onnx` | `1576d28781b2dbcf64069e8633edf518e9431f0c659264b630d241807dc6d99f` |
| `multilingual.tiktoken` | `.tiktoken` | `b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126` |
