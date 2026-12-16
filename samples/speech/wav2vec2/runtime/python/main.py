# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Transcribe a single recording using Wav2Vec2 on RDK X5."""

from contextlib import closing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from samples.speech.wav2vec2.runtime.python.cli import (
    build_parser, save_transcript)


def main(argv=None) -> int:
    """Run the selected model once and save the transcript.

    Args:
        argv: Optional sequence of command-line arguments.

    Returns:
        Zero on success, or two for input, model or runtime errors.
    """
    args = build_parser().parse_args(argv)
    try:
        from samples.speech.wav2vec2.runtime.python.wav2vec2 import Wav2Vec2
        from utils.py_utils.audio_utils import load_waveform

        audio = load_waveform(args.test_audio)
        with closing(Wav2Vec2(
            args.model_path, target=args.target, vocab_path=args.vocab_path,
            blank_id=args.blank_id,
        )) as model:
            model.runner.set_scheduling_params(priority=args.priority,
                                               bpu_cores=args.bpu_cores)
            text = model.predict(audio)
        save_transcript(text, args.text_save_path)
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
