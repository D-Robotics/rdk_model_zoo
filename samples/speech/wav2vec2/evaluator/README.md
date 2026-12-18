English | [简体中文](README_cn.md)

# Wav2Vec2 Base 960h evaluation

<a id="dataset"></a>
## Dataset

The bundled English [WAV](../test_data/test_audio.wav) has one [reference](../test_data/reference.json). For more clips, place the files in one directory and create a UTF-8 JSON object mapping each filename, including its extension, to its transcript.

For OpenSLR 12, follow the [LibriSpeech preparation](../../../../datasets/librispeech/README.md) guide to verify and extract `test-clean` (2,620 utterances, 40 speakers, CC BY 4.0). Preserve `test-clean/<speaker>/<chapter>/` with its FLAC and `.trans.txt` files.

<a id="directory"></a>
## Directory structure

- [eval.py](eval.py) — score matched filenames in one directory
- [eval_librispeech.py](eval_librispeech.py) — score complete utterances in an extracted split
- [summary.json](results/librispeech-test-clean-x5/summary.json) — archived X5 measurements and model SHA-256

<a id="environment"></a>
## Environment

Use the [X5 Python environment](../runtime/python/README.md#environment) and [prepared files](../model/README.md). The evaluator reuses `Wav2Vec2` and the same preprocessing and decoding as the CLI. Install FFmpeg for FLAC decoding by `eval_librispeech.py`.

<a id="command"></a>
## Evaluation Command

From the repository root on X5, run the bundled check. Replace `--audio-dir` and `--ground-truth` together for your own files.

```bash
cd samples/speech/wav2vec2/evaluator
python3 eval.py --target x5 --audio-dir ../test_data \
  --ground-truth ../test_data/reference.json --json-save-path wav2vec2_asr_results.json
```

Stay in the evaluator directory and select a fresh output directory for each LibriSpeech run.

```bash
python3 eval_librispeech.py --target x5 \
  --split-dir "$HOME/datasets/openslr-12/LibriSpeech/test-clean" \
  --output-dir "$HOME/wav2vec2-test-clean-results"
```

<a id="metrics"></a>
## Metrics

WER divides word substitutions, insertions and deletions by reference word count. Words are split on whitespace, preserving case and punctuation. `eval.py` averages the WER of the matched recordings with equal weight. Unmatched files are skipped and zero matches are an error.

`eval_librispeech.py` divides total word edits by total reference words (corpus WER). One warm-up is excluded. Forward time covers the runtime call. End-to-end time runs from FLAC decoding through greedy CTC decoding. RTF divides the sum of these times by the original duration of the scored audio. Scoring, loading the model, skipped files and report writes are excluded.

<a id="outputs"></a>
## Outputs

`wav2vec2_asr_results.json` in the current directory contains `total_files`, `matched`, `avg_wer`, `elapsed_sec` and a `results` array with each file, reference, hypothesis and WER.

The LibriSpeech evaluator streams `utterances.tsv` to `--output-dir` during the run and writes `summary.json` on completion. The repository retains the summary only. An existing report, missing transcript, unreadable file or inference error stops the run.

<a id="reference-results"></a>
## Reference Results

**Board regression, 2026-12-16.** On RDK X5 V1.0 with RDK OS 3.5.0, Python 3.10.12, NumPy 1.26.4, SciPy 1.10.1 and the [recorded model files](../model/README.md#formats-checksums), `eval.py` returned `THE TRAIN IS COMING`. This matches the reference exactly (1/1, mean WER 0%).

**LibriSpeech on X5, 2026-11-29.** The [original summary](results/librispeech-test-clean-x5/summary.json) covers 802 complete utterances from all 40 speakers (40.25 minutes). The remaining 1,818 exceeded 65,535 samples at 16 kHz. Each eligible clip was scored once in utterance ID order.

| Corpus WER | Exact transcripts | Forward P50 | End-to-end P50 | End-to-end P95 | RTF |
| --- | --- | --- | --- | --- | --- |
| **5.49%** (355 / 6,464) | 558 / 802 | 7.78 s | 8.09 s | 8.12 s | 2.69 |

The recorded run used X5 V1.0, RDK OS 3.5.0, Linux 6.1.83 aarch64, Python 3.10.12, NumPy 1.26.4, FFmpeg 4.4.2, DNN 1.24.5 and HBRT 3.15.55.0. One process ran batch 1, priority 0, BPU core 0. CPU `schedutil` and BPU `performance` had configured maxima of 1.5 GHz and 1 GHz.

<a id="boundaries"></a>
## Supported Evaluation Scope

The historical corpus figures apply to the single-window subset only. The bundled regression checks the migrated code on one WAV. For longer recordings, define segmentation and transcript stitching before reporting results on the full split.
