English | [简体中文](README_cn.md)

# Whisper Tiny evaluation

<a id="dataset"></a>
## Dataset

The bundled English [WAV](../test_data/test_audio.wav) has one [reference](../test_data/reference.json). For more clips, place the files in one directory and create a UTF-8 JSON object mapping each filename, including its extension, to its transcript.

<a id="directory"></a>
## Directory structure

- [eval.py](eval.py) — score matched filenames in one directory

<a id="environment"></a>
## Environment

Use the [X5 Python environment](../runtime/python/README.md#environment) and [prepared files](../model/README.md). The evaluator reuses `Whisper` and the same preprocessing and decoding as the CLI. The encoder uses `hbm_runtime`. The decoder uses ONNX Runtime CPU 1.23.2.

<a id="command"></a>
## Evaluation Command

From the repository root on X5, run the bundled check. Replace `--audio-dir` and `--ground-truth` together for your own files.

```bash
cd samples/speech/whisper/evaluator
python3 eval.py --target x5 --audio-dir ../test_data \
  --ground-truth ../test_data/reference.json --json-save-path whisper_asr_results.json
```

<a id="metrics"></a>
## Metrics

WER divides word substitutions, insertions and deletions by reference word count. Words are split on whitespace, preserving case and punctuation. `eval.py` averages the WER of the matched recordings with equal weight. Unmatched files are skipped and zero matches are an error. For Chinese word-level evaluation, apply the same word segmentation to both texts before scoring.

<a id="outputs"></a>
## Outputs

`whisper_asr_results.json` in the current directory contains `total_files`, `matched`, `avg_wer`, `elapsed_sec` and a `results` array with each file, reference, hypothesis and WER.

<a id="reference-results"></a>
## Reference Results

**Board regression, 2026-12-16.** On RDK X5 V1.0 with RDK OS 3.5.0, Python 3.10.12, NumPy 1.26.4, SciPy 1.10.1 and the [recorded model files](../model/README.md#formats-checksums), `eval.py` returned `Please open the window.`. This matches the reference exactly (1/1, mean WER 0%).

**Host verification.** The [conversion report](https://github.com/Lwen1243/RDK_x5_asr_docker/blob/649dcca75e9fbeb33b32709d3d0a1635d2c219f9/README.md#本机验证) used 45 calibration inputs. On five held-out examples `HB_ONNXRuntime` quantized encoder outputs reached mean cosine similarity **0.9960** (0.9946–0.9972) to the float encoder. With the same CPU decoder, both encoders gave identical transcripts on three separate synthetic English clips.

<a id="boundaries"></a>
## Supported Evaluation Scope

The board result covers one English WAV, one 30-second input window and greedy decoding. Corpus WER, Chinese accuracy, latency percentiles and real-time factor still require a separate board benchmark. The host comparison only measures agreement with the floating-point reference.
