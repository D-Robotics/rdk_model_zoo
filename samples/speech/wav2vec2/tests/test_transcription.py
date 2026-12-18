# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Host regression tests for the X5 waveform binding, CTC and WER."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np

from samples.speech.wav2vec2.evaluator import eval_librispeech
from samples.speech.wav2vec2.runtime.python import cli, compare_accuracy, main
from samples.speech.wav2vec2.runtime.python.wav2vec2 import (
    INPUT_SAMPLES, Wav2Vec2, waveform_input)
from utils.py_utils.asr_evaluation import evaluate_directory
from utils.py_utils.audio_utils import load_waveform
from utils.py_utils.text_metrics import word_errors


class FakeRuntime:
    """Simulate the physical X5 layout without installing the SDK."""

    model_names = ["ctc"]
    input_names = {"ctc": ["input"]}
    output_names = {"ctc": ["output"]}
    input_shapes = {"ctc": {"input": [1, INPUT_SAMPLES, 1, 1]}}
    output_shapes = {"ctc": {"output": [1, 204, 32, 1]}}
    input_dtypes = {"ctc": {"input": "F32"}}
    output_dtypes = {"ctc": {"output": "F32"}}

    def __init__(self, path):
        self.logits = np.zeros((1, 204, 32, 1), dtype=np.float32)
        for index, token in enumerate([5, 5, 0, 5, 4, 6]):
            self.logits[0, index, token, 0] = 1

    def run(self, inputs):
        self.waveform = inputs["ctc"]["input"]
        return {"ctc": {"output": self.logits}}


class Wav2Vec2Tests(unittest.TestCase):

    def setUp(self):
        self.model = Wav2Vec2(cli.MODEL_PATH, target="x5",
                              runtime_factory=FakeRuntime)
        self.addCleanup(self.model.close)

    def test_stages_match_predict_and_keep_blanks_between_repeats(self):
        audio = load_waveform(cli.TEST_DATA / "test_audio.wav")
        inputs = self.model.preprocess(audio)
        self.assertEqual(inputs["input"].shape, (1, INPUT_SAMPLES, 1, 1))
        self.assertEqual(inputs["input"].dtype, np.float32)
        logits = self.model.infer(inputs)
        self.assertEqual(self.model.postprocess(logits), "EE T")
        self.assertEqual(self.model.predict(audio), "EE T")
        self.model.runner.runtime.logits.fill(0)
        self.assertEqual(self.model.postprocess(logits), "EE T")
        self.assertEqual(self.model.predict(audio), "")
        self.model.close()
        self.assertFalse(self.model.runner.loaded)

    def test_window_padding_and_truncation_before_normalization(self):
        short = np.array([1, -1], dtype=np.float32)
        expected = np.array([1, -1, 0, 0], np.float32) / np.sqrt(0.5000001)
        np.testing.assert_allclose(waveform_input(short, 4), expected,
                                   atol=1e-6)
        np.testing.assert_array_equal(waveform_input([1, -1, 0, 0, 5], 4),
                                      waveform_input(short, 4))
        for invalid in ([], [[1, 2]], [np.nan]):
            with self.assertRaises(ValueError):
                self.model.preprocess(invalid)
        with self.assertRaises(ValueError):
            self.model.postprocess(np.zeros((1, 31), np.float32))

    def test_invalid_metadata_and_target_fail_before_inference(self):
        runtime = FakeRuntime(None)
        runtime.input_shapes = {"ctc": {"input": [1, 246000]}}
        with self.assertRaisesRegex(ValueError, "65535"):
            Wav2Vec2(cli.MODEL_PATH, target="x5",
                      runtime_factory=lambda _: runtime)
        runtime = FakeRuntime(None)
        runtime.output_names = {"ctc": ["other"]}
        with self.assertRaisesRegex(ValueError, "output"):
            Wav2Vec2(cli.MODEL_PATH, target="x5",
                      runtime_factory=lambda _: runtime)
        with self.assertRaisesRegex(ValueError, "requires X5"):
            Wav2Vec2(cli.MODEL_PATH, target="s100", runtime_factory=FakeRuntime)
        self.assertEqual(main.build_parser().parse_args([]).model_path,
                         cli.MODEL_PATH)

    def test_mean_and_corpus_wer_have_different_denominators(self):
        self.assertEqual(word_errors("A B C", "A D C E"), 2)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            report = evaluate_directory(
                cli.TEST_DATA, cli.TEST_DATA / "reference.json",
                lambda _: "THE TRAIN WAS COMING", folder / "scores.json")
            self.assertEqual(report["avg_wer"], 0.25)
            cases = {"1-1-0": ("first", "EE T"), "2-1-0": ("second", "EE"),
                     "3-1-0": ("long", "EXCLUDED")}
            recordings = [np.zeros(size, np.float32)
                          for size in (100, INPUT_SAMPLES, INPUT_SAMPLES + 1)]
            with mock.patch.object(eval_librispeech, "_decode_flac",
                                   side_effect=recordings):
                summary = eval_librispeech._benchmark(
                    self.model, cases, folder / "utterances.tsv")
            self.assertEqual(summary["scored_utterances"], 2)
            self.assertEqual(summary["excluded_over_input_length"], 1)
            self.assertEqual(summary["corpus_wer"], 1 / 3)
            self.assertEqual(summary["exact_transcripts"], 1)
            self.assertEqual(summary["scored_speakers"], 2)

    def test_board_summary_retains_full_subset_accounting(self):
        path = (cli.SAMPLE_DIR / "evaluator/results/librispeech-test-clean-x5"
                / "summary.json")
        summary = json.loads(path.read_text())
        self.assertEqual(summary["model"], cli.MODEL_PATH.name)
        self.assertEqual(summary["scored_utterances"]
                         + summary["excluded_over_input_length"], 2620)
        self.assertAlmostEqual(summary["corpus_wer"], 355 / 6464)
        self.assertAlmostEqual(summary["rtf"], summary["end_to_end_total_s"]
                               / summary["audio_seconds"])


    def test_nested_output_is_replaced_in_utf8(self):
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            path = Path(folder) / "output" / "result.txt"
            cli.save_transcript("旧结果", path)
            self.assertEqual(path.read_text(encoding="utf-8"), "旧结果")
            cli.save_transcript("", path)
            self.assertEqual(path.read_bytes(), b"")


    def test_comparison_rejects_mismatched_frame_counts(self):
        logits = FakeRuntime(None).logits.reshape(204, 32)
        result = compare_accuracy.compare_one(
            logits, logits.copy(), 0, "test.wav", self.model.vocab)
        self.assertEqual(result["float_text"], self.model.postprocess(logits))
        self.assertEqual(result["token_cer"], 0)
        with self.assertRaisesRegex(ValueError, "matching finite logits"):
            compare_accuracy.compare_one(
                logits, logits[:-1], 0, "test.wav", self.model.vocab)
