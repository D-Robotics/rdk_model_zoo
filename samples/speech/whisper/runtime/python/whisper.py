# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Whisper Tiny speech encoder and autoregressive multilingual decoder."""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np

from samples.speech.whisper.runtime.python import whisper_preprocess as frontend
from utils.py_utils.speech_runtime import speech_runner

AUDIO_SHAPE = (1, 1500, 384)
MEL_SHAPE = (1, 80, 3000, 1)


class WhisperEncoder:
    """Convert one mono waveform to the Tiny encoder's hidden states."""

    def __init__(self, path, *, target, mel_filters_path=None,
                 runtime_factory=None):
        """Bind the X5 encoder and prepare one reusable Mel filterbank.

        Args:
            path: Compiled Tiny encoder file.
            target: Requested board, auto or x5.
            mel_filters_path: Optional custom filter weights for this encoder.
            runtime_factory: Optional SDK substitute for host tests.
        """
        self.filters = frontend.mel_filterbank(mel_filters_path)
        self.runner = speech_runner(
            path, target=target, sample_id="whisper", input_name="x",
            output_name="out", input_shape=MEL_SHAPE,
            output_shape=AUDIO_SHAPE,
            runtime_factory=runtime_factory)

    def preprocess(self, audio: np.ndarray) -> dict[str, np.ndarray]:
        """Transform the first 30 seconds of audio into log-Mel features.

        Args:
            audio: Finite, one-dimensional mono waveform at 16 kHz.

        Returns:
            Named float32 features with logical shape (1, 80, 3000, 1).
        """
        features = frontend.encoder_input(audio, self.filters)
        shape = self.runner.binding.metadata.input_shapes["x"]
        return {"x": features.reshape(shape)}

    def infer(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
        """Run the board encoder on one preprocessed feature tensor.

        Args:
            inputs: Named tensor mapping returned by preprocess.

        Returns:
            Owned float32 hidden states in the encoder's physical layout.
        """
        return self.runner(inputs)

    def postprocess(self, states: np.ndarray) -> np.ndarray:
        """Restore the logical layout used by the CPU decoder.

        Args:
            states: Validated encoder output, including any SDK padding axes.

        Returns:
            Float32 features in batch, time, channel order (1, 1500, 384).
        """
        return states.reshape(AUDIO_SHAPE)


class WhisperDecoder:
    """Greedily generate one transcription with a fresh prompt per recording."""

    def __init__(self, path, vocab_path, language, *, session_factory=None):
        """Load the exported ONNX decoder and its multilingual token ranks.

        Args:
            path: Tiny decoder ONNX file.
            vocab_path: Multilingual .tiktoken file from the same export.
            language: English (en) or Chinese (zh).
            session_factory: Optional ONNX Runtime substitute for host tests.

        Raises:
            ValueError: If the decoder metadata or vocabulary is incompatible.
        """
        languages = {"en": frontend.TASK_EN, "zh": frontend.TASK_ZH}
        if language not in languages:
            raise ValueError("Whisper Tiny expects language en or zh")
        self.prompt = (frontend.SOT, languages[language], frontend.TRANSCRIBE,
                       frontend.NO_TIMESTAMPS)
        self.vocab = {}
        with Path(vocab_path).open("rb") as source:
            for line in source:
                if line.strip():
                    piece, rank = line.split()
                    self.vocab[int(rank)] = base64.b64decode(
                        piece, validate=True)
        if set(self.vocab) != set(range(frontend.END_TOKEN)):
            raise ValueError("Expected the multilingual Tiny vocabulary")
        if session_factory is None:
            import onnxruntime as ort
            session_factory = ort.InferenceSession
        self.session = session_factory(
            str(path), providers=["CPUExecutionProvider"])
        inputs = {item.name: item for item in self.session.get_inputs()}
        outputs = self.session.get_outputs()
        if (set(inputs) != {"tokens", "audio"}
                or inputs["tokens"].type != "tensor(int64)"
                or len(inputs["tokens"].shape) != 2
                or inputs["tokens"].shape[0] != 1
                or isinstance(inputs["tokens"].shape[1], int)
                or inputs["audio"].type != "tensor(float)"
                or tuple(inputs["audio"].shape) != AUDIO_SHAPE
                or len(outputs) != 1 or outputs[0].name != "out"
                or outputs[0].type != "tensor(float)"
                or len(outputs[0].shape) != 3
                or outputs[0].shape[-1] != 51865):
            raise ValueError("Expected Tiny decoder inputs tokens and audio "
                             "and output out with 51,865 scores per token")

    def preprocess(self, states: np.ndarray) -> dict[str, np.ndarray]:
        """Build the decoder input for a new utterance.

        Args:
            states: Encoder features shaped (1, 1500, 384).

        Returns:
            Float32 encoder features and a four-token int64 prompt.
        """
        if (states.shape != AUDIO_SHAPE or states.dtype != np.float32
                or not np.isfinite(states).all()):
            raise ValueError("Expected finite float32 Tiny encoder features")
        return {"audio": states, "tokens": np.array([self.prompt], np.int64)}

    def infer(self, inputs: dict[str, np.ndarray]) -> list[int]:
        """Run greedy autoregressive decoding without timestamps.

        Args:
            inputs: Initial prompt and audio tensors for one recording.

        Returns:
            Up to 224 text token IDs, stopping at the first end token.
        """
        tokens = inputs["tokens"]
        generated = []
        for _ in range(224):
            logits, = self.session.run(
                ["out"], {"audio": inputs["audio"], "tokens": tokens})
            if (logits.shape != (1, tokens.shape[1], 51865)
                    or logits.dtype != np.float32):
                raise ValueError("Unexpected Whisper Tiny decoder output")
            scores = logits[0, -1, :frontend.END_TOKEN + 1]
            if not np.isfinite(scores).all():
                raise ValueError("Whisper decoder produced nonfinite scores")
            token = int(np.argmax(scores))
            if token == frontend.END_TOKEN:
                break
            generated.append(token)
            tokens = np.asarray([self.prompt + tuple(generated)],
                                dtype=np.int64)
        return generated

    def postprocess(self, tokens: list[int]) -> str:
        """Decode the complete token stream so split UTF-8 characters survive.

        Args:
            tokens: Text IDs without prompt or end token.

        Returns:
            Stripped text, including an empty string for immediate end of text.
        """
        data = b"".join(self.vocab[token] for token in tokens)
        return data.decode("utf-8", errors="replace").strip()


class Whisper:
    """Transcribe one recording using an X5 encoder and a CPU ONNX decoder."""

    def __init__(self, encoder_path, decoder_path, vocab_path, *, target="auto",
                 language="en", mel_filters_path=None, runtime_factory=None,
                 session_factory=None):
        """Initialize a reusable, sequential Whisper Tiny pipeline.

        Args:
            encoder_path: Compiled X5 encoder binary.
            decoder_path: Decoder ONNX exported with dynamic token length.
            vocab_path: Matching multilingual token ranks.
            target: Board selection, auto or x5.
            language: Language used to start each transcript.
            mel_filters_path: Optional custom 80 by 201 text filterbank.
            runtime_factory: Optional encoder SDK substitute for host tests.
            session_factory: Optional decoder session substitute for host tests.
        """
        self.encoder = WhisperEncoder(
            encoder_path, target=target, mel_filters_path=mel_filters_path,
            runtime_factory=runtime_factory)
        self.runner = self.encoder.runner
        try:
            self.decoder = WhisperDecoder(decoder_path, vocab_path, language,
                                          session_factory=session_factory)
        except Exception:
            self.runner.unload()
            raise

    def preprocess(self, audio: np.ndarray) -> dict[str, np.ndarray]:
        """Build named float32 log-Mel features from one mono 16 kHz clip."""
        return self.encoder.preprocess(audio)

    def infer(self, inputs: dict[str, np.ndarray]) -> list[int]:
        """Pass the X5 encoder states to the decoder and return text IDs."""
        states = self.encoder.postprocess(self.encoder.infer(inputs))
        return self.decoder.infer(self.decoder.preprocess(states))

    def postprocess(self, tokens: list[int]) -> str:
        """Convert the generated text IDs to a single Unicode transcript."""
        return self.decoder.postprocess(tokens)

    def predict(self, audio: np.ndarray) -> str:
        """Transcribe a single waveform with a fresh decoder prompt.

        Args:
            audio: Mono 16 kHz audio as a finite float32 vector.

        Returns:
            Decoded UTF-8 text, with surrounding whitespace trimmed.
        """
        features = self.preprocess(audio)
        tokens = self.infer(features)
        return self.postprocess(tokens)

    def close(self) -> None:
        """Release both model sessions at the end of the pipeline lifetime."""
        self.runner.unload()
        self.decoder.session = None
