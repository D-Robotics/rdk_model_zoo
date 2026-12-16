English | [简体中文](README_cn.md)

# Wav2Vec2 Base 960h model files

<a id="artifacts"></a>
## Artifacts

| Artifact | Format | Target | Stage | Source |
| --- | --- | --- | --- | --- |
| `wav2vec2_base_960h_1x65535_x5.bin` | `.bin` | `x5` | Waveform to CTC scores | Manual compilation |

<a id="directory"></a>
## Directory structure

This directory holds the local runtime files and these instructions. The X5 manifest lists manual preparation. No official prebuilt download is available yet.

<a id="preparation"></a>
## Preparation

1. Run the [export, calibration and compilation steps](../conversion/README.md) for Wav2Vec2 Base 960h. Keep the filenames below.
2. Copy the resulting files into `samples/speech/wav2vec2/model/` on X5. Keep the rest of the checkout, including `utils/`.
3. Run the following command in this directory on the host and board. If the two sets of hashes differ, copy the affected files again before running inference.

```bash
sha256sum wav2vec2_base_960h_1x65535_x5.bin vocab.json
```

<a id="accompanying-files"></a>
## Accompanying Files

The required [vocab.json](vocab.json) maps 32 CTC symbols to IDs. With `--vocab-path` unset, the runtime searches beside the binary first and falls back to the bundled file. The default blank ID is 0.

<a id="local-paths"></a>
## Local Paths

- `--model-path` → `samples/speech/wav2vec2/model/wav2vec2_base_960h_1x65535_x5.bin`
- `--vocab-path` → `samples/speech/wav2vec2/model/vocab.json` (bundled fallback)

<a id="formats-checksums"></a>
## Formats & Checksums

Publisher checksums are pending (`sha256: null (unknown)`). The values below identify the local files checked with `sha256sum` on X5 on 2026-12-16. Calibration inputs and tool versions can change rebuild hashes.

| File | Format | Local SHA-256 |
| --- | --- | --- |
| `wav2vec2_base_960h_1x65535_x5.bin` | `.bin` | `a7f81ce77a3c94488b17ab074df6cd09e3d2ae5b23dc1de25e28cff9db51afbf` |
| `vocab.json` | `.json` | `077ae8cb5e91669233bafb2e28657d4e61a0e42e429a71d7743e8f4381dd47cd` |

The binary digest also matches the [LibriSpeech run](../evaluator/results/librispeech-test-clean-x5/summary.json).
