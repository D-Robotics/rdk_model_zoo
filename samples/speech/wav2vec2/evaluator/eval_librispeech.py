#!/usr/bin/env python3
# Copyright (c) 2026 D-Robotics Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Benchmark complete LibriSpeech utterances that fit an X5 Wav2Vec2 input."""

from __future__ import annotations

import argparse
import csv
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from samples.speech.wav2vec2.runtime.python import wav2vec2
from samples.speech.wav2vec2.runtime.python.cli import MODEL_PATH
from utils.py_utils.assets import sha256_file
from utils.py_utils.text_metrics import word_errors


def _read_split(root: Path) -> dict[str, tuple[Path, str]]:
    """Pair each original FLAC with exactly one official transcript.

    Args:
        root: Extracted split directory containing speaker/chapter folders.

    Returns:
        Map from utterance ID to audio path and reference text.

    Raises:
        ValueError: If an ID is duplicated or the two inventories differ.
    """
    references = {}
    for path in sorted(root.glob("*/*/*.trans.txt")):
        for line in path.read_text(encoding="utf-8").splitlines():
            key, reference = line.split(maxsplit=1)
            if key in references:
                raise ValueError(f"Duplicate transcript for {key}")
            references[key] = (path.parent / f"{key}.flac", reference)
    paths = {path for path, _ in references.values()}
    if not references or paths != set(root.glob("*/*/*.flac")):
        raise ValueError(f"Audio and transcript inventories differ in {root}")
    return references


def _decode_flac(path: Path) -> np.ndarray:
    """Decode a recording at the runtime's sampling rate.

    Args:
        path: Path to the original LibriSpeech FLAC file.

    Returns:
        The complete mono waveform as a one-dimensional float32 array.
    """
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-ac", "1", "-ar", str(wav2vec2.SAMPLE_RATE), "-f", "f32le", "pipe:1",
    ]
    waveform = np.frombuffer(subprocess.check_output(command), dtype="<f4")
    if not waveform.size:
        raise ValueError(f"Empty audio file: {path}")
    return waveform


def main() -> None:
    """Run the single-window benchmark and write per-utterance evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", required=True, type=Path,
                        help="Extracted LibriSpeech split, e.g. test-clean.")
    parser.add_argument("--target", choices=("auto", "x5"), default="auto",
                        help="Board identity for the benchmark.")
    parser.add_argument("--model-path", type=Path,
                        default=MODEL_PATH,
                        help="Compiled X5 model to benchmark.")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="Directory for new benchmark reports.")
    args = parser.parse_args()

    cases = _read_split(args.split_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows_path = args.output_dir / "utterances.tsv"
    summary_path = args.output_dir / "summary.json"
    if rows_path.exists() or summary_path.exists():
        parser.error("Choose an output directory without an existing benchmark")

    with closing(wav2vec2.Wav2Vec2(
            args.model_path, target=args.target)) as model:
        model.runner.set_scheduling_params(priority=0, bpu_cores=[0])
        model.predict(np.zeros(model.num_samples, dtype=np.float32))
        summary = _benchmark(model, cases, rows_path)
    summary.update(split=args.split_dir.name, model=args.model_path.name,
                   model_sha256=sha256_file(args.model_path))
    report = json.dumps(summary, indent=2) + "\n"
    summary_path.write_text(report, encoding="utf-8")
    print(report, end="")


def _benchmark(model, cases, rows_path: Path) -> dict:
    """Score all complete utterances and report corpus-level word errors."""

    latency_ms = []
    forward_ms = []
    speakers = set()
    skipped = words = errors = samples = exact = 0
    with rows_path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(("utterance_id", "samples", "reference_words",
                         "word_errors", "forward_ms", "end_to_end_ms",
                         "reference", "hypothesis"))
        for key in sorted(cases):
            path, reference = cases[key]
            start = time.perf_counter()
            audio = _decode_flac(path)
            if audio.size > model.num_samples:
                skipped += 1
                continue
            inputs = model.preprocess(audio)
            before_forward = time.perf_counter()
            outputs = model.infer(inputs)
            after_forward = time.perf_counter()
            hypothesis = model.postprocess(outputs)
            end = time.perf_counter()
            forward = (after_forward - before_forward) * 1000
            latency = (end - start) * 1000
            edits = word_errors(reference, hypothesis)
            num_words = len(reference.split())
            writer.writerow((key, audio.size, num_words, edits,
                             f"{forward:.3f}", f"{latency:.3f}", reference,
                             hypothesis))
            output.flush()
            forward_ms.append(forward)
            latency_ms.append(latency)
            speakers.add(key.split("-")[0])
            samples += audio.size
            words += num_words
            errors += edits
            exact += int(edits == 0)
            if len(latency_ms) % 25 == 0:
                print(f"Scored {len(latency_ms)} utterances", flush=True)

    if not latency_ms:
        raise ValueError("No complete utterance fits the model input")
    audio_seconds = samples / wav2vec2.SAMPLE_RATE
    return {
        "sample_rate_hz": wav2vec2.SAMPLE_RATE,
        "input_samples": model.num_samples,
        "total_utterances": len(cases),
        "excluded_over_input_length": skipped,
        "scored_utterances": len(latency_ms),
        "scored_speakers": len(speakers),
        "audio_seconds": audio_seconds,
        "reference_words": words,
        "word_errors": errors,
        "corpus_wer": errors / words,
        "exact_transcripts": exact,
        "forward_p50_ms": float(np.median(forward_ms)),
        "end_to_end_p50_ms": float(np.median(latency_ms)),
        "end_to_end_p95_ms": float(np.percentile(latency_ms, 95)),
        "end_to_end_total_s": sum(latency_ms) / 1000,
        "rtf": sum(latency_ms) / (1000 * audio_seconds),
    }


if __name__ == "__main__":
    main()
