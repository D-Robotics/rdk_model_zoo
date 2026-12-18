# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Options and default paths for the Wav2Vec2 board sample."""

import argparse
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parents[2]
TEST_DATA = SAMPLE_DIR / "test_data"
MODEL_DIR = SAMPLE_DIR / "model"
MODEL_PATH = MODEL_DIR / "wav2vec2_base_960h_1x65535_x5.bin"


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Register model, language and board scheduling options for both CLIs.

    Args:
        parser: Parser for single-file transcription or directory evaluation.
    """
    parser.add_argument("--target", choices=("auto", "x5"), default="auto",
                        help="Board identity (auto detects the local board).")
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH,
                        help="X5 waveform-to-CTC binary.")
    parser.add_argument("--vocab-path", type=Path, default=None,
                        help="CTC JSON (default: beside the model or bundled).")
    parser.add_argument("--blank-id", type=int, default=0,
                        help="CTC blank token ID.")
    parser.add_argument("--language", choices=("en",), default="en",
                        help="Base 960h checkpoint language.")
    parser.add_argument("--priority", type=int, default=0,
                        help="Runtime priority from 0 to 255.")
    parser.add_argument("--bpu-cores", type=int, nargs="+", default=[0],
                        help="BPU core indices for X5.")


def build_parser() -> argparse.ArgumentParser:
    """Build the transcription parser without loading the board SDK."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--test-audio", type=Path,
                        default=TEST_DATA / "test_audio.wav",
                        help="Input audio recording.")
    parser.add_argument("--text-save-path", type=Path,
                        default=TEST_DATA / "result.txt",
                        help="Destination for the UTF-8 transcript.")
    return parser


def save_transcript(text: str, path: Path) -> None:
    """Save a UTF-8 transcript and report its location.

    Args:
        text: Decoded utterance, possibly empty.
        path: Destination file, including any new parent directories.

    Raises:
        OSError: If the output directory or file cannot be written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Transcription: {text}")
    print(f"Saved to {path}")
