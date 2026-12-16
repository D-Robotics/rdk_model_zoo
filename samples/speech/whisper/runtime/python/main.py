# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Transcribe a single recording using Whisper on RDK X5."""

from contextlib import closing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from samples.speech.whisper.runtime.python.cli import (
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
        from samples.speech.whisper.runtime.python.whisper import Whisper
        from utils.py_utils.audio_utils import load_waveform

        audio = load_waveform(args.test_audio)
        with closing(Whisper(
            args.encoder_model_path, args.decoder_model_path, args.vocab_path,
            target=args.target, language=args.language,
            mel_filters_path=args.mel_filters_path,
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
