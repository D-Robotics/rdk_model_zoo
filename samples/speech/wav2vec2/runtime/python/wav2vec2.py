# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Wav2Vec2 Base 960h waveform preparation and greedy English CTC decoding."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from utils.py_utils.audio_utils import fit_waveform
from utils.py_utils.speech_runtime import speech_runner

SAMPLE_RATE = 16000
INPUT_SAMPLES = 65535
MODEL_DIR = Path(__file__).resolve().parents[2] / "model"


def waveform_input(audio: np.ndarray, num_samples: int) -> np.ndarray:
    """Normalize a padded or trimmed 16 kHz mono float32 waveform.

    Args:
        audio: One-dimensional, finite audio samples in recording order.
        num_samples: Waveform length used for both calibration and inference.

    Returns:
        Standardized float32 samples, including any trailing zero padding.
    """
    waveform = fit_waveform(audio, num_samples)
    scale = np.sqrt(waveform.var() + np.float32(1e-7))
    return (waveform - waveform.mean()) / scale


def ctc_greedy_decode(logits: np.ndarray, blank_id: int = 0) -> list[int]:
    """Collapse frame predictions and remove the CTC blank.

    Args:
        logits: Matrix indexed by frame and vocabulary entry.
        blank_id: ID to discard after collapsing consecutive repeats.

    Returns:
        Decoded token IDs in order.
    """

    token_ids = np.argmax(logits, axis=-1)
    return [
        int(t) for t, _ in itertools.groupby(token_ids) if int(t) != blank_id
    ]


def token_ids_to_text(token_ids: list[int], vocab: dict[int, str]) -> str:
    """Join collapsed CTC tokens, translating word separators into spaces.

    Args:
        token_ids: Token sequence without CTC blanks and repeats.
        vocab: Tokens indexed by their checkpoint IDs.

    Returns:
        Text with special tokens removed and whitespace trimmed.
    """
    pieces = (vocab[token_id] for token_id in token_ids)
    return "".join(" " if token == "|" else token
                   for token in pieces if not token.startswith("<")).strip()


class Wav2Vec2:
    """Transcribe one fixed window with the X5 Base 960h CTC model.

    Attributes:
        num_samples: Number of audio samples per model input.
        vocab: Token strings indexed by logit column.
        runner: Board runner owning the model session.
    """

    def __init__(self, model_path, *, target="auto", vocab_path=None,
                 blank_id=0, runtime_factory=None):
        """Load the English vocabulary and bind the speech model.

        Args:
            model_path: Path to the locally compiled binary.
            target: Board identity, auto or x5.
            vocab_path: Optional token-to-ID JSON for this checkpoint.
            blank_id: CTC blank index.
            runtime_factory: Optional SDK substitute for host tests.

        Raises:
            ValueError: For incompatible vocabulary, target or tensor metadata.
        """
        vocab = Path(model_path).with_name("vocab.json")
        if vocab_path is not None:
            vocab = Path(vocab_path)
        elif not vocab.is_file():
            vocab = MODEL_DIR / "vocab.json"
        tokens = json.loads(vocab.read_text(encoding="utf-8"))
        if (not isinstance(tokens, dict) or len(tokens) != 32
                or any(type(i) is not int for i in tokens.values())
                or set(tokens.values()) != set(range(32))
                or blank_id not in range(32)):
            raise ValueError("Expected 32 unique CTC IDs and a valid blank ID")
        self.vocab = {i: token for token, i in tokens.items()}
        self.blank_id = blank_id
        self.num_samples = INPUT_SAMPLES
        self.runner = speech_runner(
            model_path, target=target, sample_id="wav2vec2", input_name="input",
            output_name="output", input_shape=(1, INPUT_SAMPLES),
            output_shape=(1, 204, 32),
            runtime_factory=runtime_factory)
        self.input_shape = self.runner.binding.metadata.input_shapes["input"]

    def preprocess(self, audio: np.ndarray) -> dict[str, np.ndarray]:
        """Prepare the runtime's named float32 waveform tensor.

        Args:
            audio: Nonempty finite mono samples at 16 kHz.

        Returns:
            The normalized waveform in the physical shape reported by X5.
        """
        waveform = waveform_input(audio, self.num_samples)
        return {"input": waveform.reshape(self.input_shape)}

    def infer(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Execute the X5 graph for one recording.

        Args:
            inputs: Named float32 tensor from preprocess.

        Returns:
            Owned float32 logits of shape (204, 32), indexed by frame and ID.
        """
        return self.runner(inputs).reshape(204, 32)

    def postprocess(self, logits: np.ndarray) -> str:
        """Decode a sequence of CTC scores.

        Args:
            logits: Finite float32 scores with 32 columns and one row per frame.

        Returns:
            English text, or an empty string for a blank-only sequence.

        Raises:
            ValueError: If the time or vocabulary dimension is invalid.
        """
        if (logits.ndim != 2 or not logits.shape[0] or logits.shape[1] != 32
                or logits.dtype != np.float32 or not np.isfinite(logits).all()):
            raise ValueError("Expected finite float32 CTC scores [T, 32]")
        ids = ctc_greedy_decode(logits, self.blank_id)
        return token_ids_to_text(ids, self.vocab)

    def predict(self, audio: np.ndarray) -> str:
        """Transcribe one 16 kHz waveform with no state across recordings.

        Args:
            audio: Mono float32 samples, trimmed or padded to one window.

        Returns:
            Greedy CTC transcript.
        """
        inputs = self.preprocess(audio)
        logits = self.infer(inputs)
        return self.postprocess(logits)

    def close(self) -> None:
        """Release the board model after the last recording."""
        self.runner.unload()
