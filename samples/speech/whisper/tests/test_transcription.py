# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Host regression tests for the Tiny frontend and hybrid ASR pipeline."""

import base64
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from samples.speech.whisper.runtime.python import cli, main
from samples.speech.whisper.runtime.python import whisper_preprocess as frontend
from samples.speech.whisper.runtime.python.whisper import (
    AUDIO_SHAPE, MEL_SHAPE, Whisper)
from utils.py_utils.asr_evaluation import evaluate_directory
from utils.py_utils.audio_utils import load_waveform


class FakeEncoder:
    """Emulate the X5 encoder with a trailing singleton output axis."""

    model_names = ["enc"]
    input_names = {"enc": ["x"]}
    output_names = {"enc": ["out"]}
    input_shapes = {"enc": {"x": list(MEL_SHAPE)}}
    output_shapes = {"enc": {"out": [1, 1500, 384, 1]}}
    input_dtypes = {"enc": {"x": "F32"}}
    output_dtypes = {"enc": {"out": "F32"}}

    def __init__(self, path):
        self.states = np.zeros((1, 1500, 384, 1), dtype=np.float32)

    def run(self, inputs):
        self.features = inputs["enc"]["x"]
        return {"enc": {"out": self.states}}


class FakeDecoder:
    """Return two pieces of a UTF-8 character followed by end of text."""

    def __init__(self, path, providers):
        self.providers = providers
        self.prompts = []

    def get_inputs(self):
        return [SimpleNamespace(name="audio", type="tensor(float)",
                                shape=AUDIO_SHAPE),
                SimpleNamespace(name="tokens", type="tensor(int64)",
                                shape=(1, "length"))]

    def get_outputs(self):
        return [SimpleNamespace(name="out", type="tensor(float)",
                                shape=(1, "length", 51865))]

    def run(self, names, inputs):
        prompt = inputs["tokens"]
        self.prompts.append(prompt.copy())
        self.audio = inputs["audio"]
        size = prompt.shape[1]
        scores = np.zeros((1, size, 51865), np.float32)
        scores[0, -1, (0, 1, frontend.END_TOKEN)[size - 4]] = 1
        scores[0, -1, frontend.NO_TIMESTAMPS] = 2
        return [scores]


class WhisperTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.vocab = Path(temp.name) / "multilingual.tiktoken"
        with cls.vocab.open("wb") as ranks:
            for rank in range(frontend.END_TOKEN):
                data = {0: b"\xe4", 1: b"\xb8\xad"}.get(rank, b"a")
                ranks.write(base64.b64encode(data) + b" %d\n" % rank)

    def test_slaney_weights_and_silence(self):
        weights = frontend.mel_filterbank()
        self.assertEqual(weights.shape, (80, 201))
        self.assertEqual(weights.dtype, np.float32)
        self.assertEqual(np.count_nonzero(weights), 391)
        # Peak weights from the original 80-channel Whisper filterbank.
        np.testing.assert_allclose(
            weights[[0, 2, 25, 44, 79], [1, 3, 24, 50, 192]],
            [0.024862595, 0.02088095, 0.02087401, 0.011678251, 0.0031647119],
            rtol=1e-6)
        features = frontend.encoder_input(np.zeros(80, np.float32), weights)
        self.assertEqual(features.shape, MEL_SHAPE)
        np.testing.assert_allclose(features, -1.5, atol=1e-6)

    def test_predict_and_stages_reset_the_language_prompt(self):
        model = Whisper(cli.ENCODER_PATH, cli.DECODER_PATH, self.vocab,
                        target="x5", language="zh", runtime_factory=FakeEncoder,
                        session_factory=FakeDecoder)
        self.addCleanup(model.close)
        waveform = load_waveform(cli.TEST_DATA / "test_audio.wav")
        inputs = model.preprocess(waveform)
        self.assertEqual(inputs["x"].dtype, np.float32)
        self.assertGreater(inputs["x"].max(), 0)
        self.assertEqual(model.postprocess(model.infer(inputs)), "中")
        self.assertEqual(model.predict(waveform), "中")
        session = model.decoder.session
        self.assertEqual(session.providers, ["CPUExecutionProvider"])
        self.assertEqual(session.audio.shape, AUDIO_SHAPE)
        self.assertEqual([p.shape[1] for p in session.prompts], [4, 5, 6] * 2)
        for prompt in session.prompts[::3]:
            self.assertEqual(prompt.dtype, np.int64)
            np.testing.assert_array_equal(
                prompt, [[50258, 50260, 50359, 50363]])
        model.close()
        self.assertFalse(model.runner.loaded)
        self.assertIsNone(model.decoder.session)

    def test_incompatible_vocabulary_and_decoder(self):
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            with TemporaryDirectory() as temp:
                empty = Path(temp) / "ranks"
                empty.touch()
                Whisper(cli.ENCODER_PATH, cli.DECODER_PATH, empty, target="x5",
                        runtime_factory=FakeEncoder,
                        session_factory=FakeDecoder)

        class FixedDecoder(FakeDecoder):
            def get_inputs(self):
                inputs = super().get_inputs()
                inputs[1].shape = (1, 4)
                return inputs

        with self.assertRaisesRegex(ValueError, "Tiny decoder"):
            Whisper(cli.ENCODER_PATH, cli.DECODER_PATH, self.vocab, target="x5",
                    runtime_factory=FakeEncoder, session_factory=FixedDecoder)

    def test_reject_invalid_waveforms_and_overrides(self):
        weights = frontend.mel_filterbank()
        for audio in ([], [np.inf], [[1, 1]]):
            with self.assertRaises(ValueError):
                frontend.encoder_input(audio, weights)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "mel.txt"
            path.write_text("0.1 0.2")
            with self.assertRaises(ValueError):
                frontend.mel_filterbank(path)

    def test_defaults_and_reference_scoring(self):
        args = main.build_parser().parse_args([])
        self.assertIsNone(args.mel_filters_path)
        self.assertEqual(args.encoder_model_path, cli.ENCODER_PATH)
        with TemporaryDirectory() as temp:
            report = evaluate_directory(
                cli.TEST_DATA, cli.TEST_DATA / "reference.json",
                lambda _: "Please open the window.", Path(temp) / "scores.json")
            self.assertEqual(report["matched"], 1)
            self.assertEqual(report["avg_wer"], 0.0)


    def test_nested_output_is_replaced_in_utf8(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            path = Path(folder) / "output" / "result.txt"
            cli.save_transcript("旧结果", path)
            self.assertEqual(path.read_text(encoding="utf-8"), "旧结果")
            cli.save_transcript("", path)
            self.assertEqual(path.read_bytes(), b"")


    def test_encoder_name_and_window_size(self):
        encoder = FakeEncoder(None)
        encoder.output_names = {"enc": ["unknown"]}
        with self.assertRaisesRegex(ValueError, "out"):
            Whisper(cli.ENCODER_PATH, cli.DECODER_PATH, self.vocab, target="x5",
                    runtime_factory=lambda _: encoder,
                    session_factory=FakeDecoder)
        weights = frontend.mel_filterbank()
        audio = np.zeros(frontend.N_SAMPLES + 10, np.float32)
        audio[frontend.N_SAMPLES:] = 1
        features = frontend.encoder_input(audio, weights)
        np.testing.assert_allclose(features, -1.5, atol=1e-6)
