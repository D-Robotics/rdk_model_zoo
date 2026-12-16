# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate Wav2Vec2 against a filename-to-transcript JSON file on X5."""

import argparse
from contextlib import closing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from samples.speech.wav2vec2.runtime.python.cli import (
    TEST_DATA, add_model_arguments)


def main() -> None:
    """Score the matched recordings and save a JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--audio-dir", type=Path, default=TEST_DATA,
                        help="Flat directory of audio files.")
    parser.add_argument("--ground-truth", type=Path,
                        default=TEST_DATA / "reference.json",
                        help="JSON mapping filenames to reference text.")
    parser.add_argument("--json-save-path", type=Path,
                        default=Path("wav2vec2_asr_results.json"),
                        help="JSON report destination.")
    args = parser.parse_args()
    from samples.speech.wav2vec2.runtime.python.wav2vec2 import Wav2Vec2
    from utils.py_utils.asr_evaluation import evaluate_directory

    try:
        with closing(Wav2Vec2(
            args.model_path, target=args.target, vocab_path=args.vocab_path,
            blank_id=args.blank_id,
        )) as model:
            model.runner.set_scheduling_params(priority=args.priority,
                                               bpu_cores=args.bpu_cores)
            report = evaluate_directory(args.audio_dir, args.ground_truth,
                                        model.predict, args.json_save_path)
        print(f"Mean WER {report['avg_wer']:.2%} over {report['matched']} "
              f"recordings. Saved to {args.json_save_path}")
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
