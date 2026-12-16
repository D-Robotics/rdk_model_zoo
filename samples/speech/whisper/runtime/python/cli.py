# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Options and default paths for the Whisper board sample."""

import argparse
from pathlib import Path

SAMPLE_DIR = Path(__file__).resolve().parents[2]
TEST_DATA = SAMPLE_DIR / "test_data"
MODEL_DIR = SAMPLE_DIR / "model"
ENCODER_PATH = MODEL_DIR / "whisper_encoder_tiny_80x3000_x5.bin"
DECODER_PATH = MODEL_DIR / "whisper_decoder_tiny.onnx"
VOCAB_PATH = MODEL_DIR / "multilingual.tiktoken"


def add_model_arguments(parser: argparse.ArgumentParser) -> None:
    """Register model, language and board scheduling options for both CLIs.

    Args:
        parser: Parser for single-file transcription or directory evaluation.
    """
    parser.add_argument("--target", choices=("auto", "x5"), default="auto",
                        help="Board identity (auto detects the local board).")
    parser.add_argument("--encoder-model-path", type=Path, default=ENCODER_PATH,
                        help="Compiled Whisper Tiny X5 encoder.")
    parser.add_argument("--decoder-model-path", type=Path, default=DECODER_PATH,
                        help="Variable-length Whisper Tiny CPU decoder ONNX.")
    parser.add_argument("--vocab-path", type=Path, default=VOCAB_PATH,
                        help="Multilingual Whisper token ranks.")
    parser.add_argument("--mel-filters-path", type=Path, default=None,
                        help="Optional 80 by 201 filter bank override.")
    parser.add_argument("--language", choices=("en", "zh"), default="en",
                        help="Transcription language for the decoder prompt.")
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
