# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Score transcriptions from a flat directory of short, labelled recordings."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Callable

from utils.py_utils.audio_utils import load_waveform
from utils.py_utils.text_metrics import word_errors


def evaluate_directory(audio_dir: Path, ground_truth: Path,
                       predict: Callable, report: Path) -> dict:
    """Run inference and calculate the arithmetic mean of utterance WERs.

    Args:
        audio_dir: Directory containing audio files named by the reference JSON.
        ground_truth: JSON object mapping basenames to transcripts.
        predict: Predictor from 16 kHz mono float32 samples to text.
        report: Path to the UTF-8 JSON report written after successful scoring.

    Returns:
        Results with per-file references, hypotheses, WERs and elapsed seconds.

    Raises:
        ValueError: If references are invalid or there is no matching audio.
        OSError: If a file cannot be read or written.
    """
    references = json.loads(ground_truth.read_text(encoding="utf-8"))
    if not isinstance(references, dict):
        raise ValueError("Expected a JSON object mapping filenames to text")
    files = sorted(path for path in audio_dir.iterdir() if path.is_file()
                   and path.suffix.lower() in (".wav", ".mp3", ".flac"))
    results = []
    start = time.perf_counter()
    for path in files:
        if path.name not in references:
            continue
        reference = references[path.name]
        if not isinstance(reference, str) or not reference.split():
            raise ValueError(f"Missing reference words for {path.name}")
        hypothesis = predict(load_waveform(path))
        errors = word_errors(reference, hypothesis)
        results.append({
            "file": path.name,
            "reference": reference,
            "hypothesis": hypothesis,
            "wer": errors / len(reference.split()),
        })
    if not results:
        raise ValueError("No audio files matched the reference transcripts")
    summary = {
        "total_files": len(files),
        "matched": len(results),
        "avg_wer": sum(row["wer"] for row in results) / len(results),
        "elapsed_sec": time.perf_counter() - start,
        "results": results,
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    return summary
