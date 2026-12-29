# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Check that the pipeline owns model construction.

``OCRPipeline.from_models`` builds both lazy stage runners from a
resolved pair, so ``main`` visibly constructs the pipeline and calls
``predict`` without creating runners or calling load itself.
"""

from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np


class SimplifiedRuntimeTests(unittest.TestCase):

    def _fake_runtime(self, contract):
        class FakeRuntime:
            model_names = [contract.model_name]
            input_names = {contract.model_name: list(contract.input_names)}
            input_shapes = {contract.model_name: dict(contract.input_shapes)}
            input_dtypes = {contract.model_name: dict(contract.input_dtypes)}
            output_names = {contract.model_name: [contract.output_name]}
            output_shapes = {contract.model_name: {contract.output_name: contract.output_shape}}
            output_dtypes = {contract.model_name: {contract.output_name: "float32"}}

            def run(self, inputs):
                return {contract.model_name: {
                    contract.output_name: np.zeros(contract.output_shape, np.float32)}}

        return FakeRuntime()

    def test_from_models_loads_only_stages_that_execute(self):
        from samples.vision.paddle_ocr.runtime.python.cli import resolve_pair
        from samples.vision.paddle_ocr.runtime.python.ocr import OCRPipeline, OCRResult

        pair = resolve_pair("x5")
        pipeline = OCRPipeline.from_models(
            pair,
            detector_runtime=self._fake_runtime(pair.detector),
            recognizer_runtime=self._fake_runtime(pair.recognizer),
        )
        self.assertFalse(pipeline.detector.runner.loaded)
        self.assertFalse(pipeline.recognizer.runner.loaded)
        image = np.zeros((64, 320, 3), np.uint8)
        result = pipeline.predict(image)
        self.assertIsInstance(result, OCRResult)
        self.assertTrue(pipeline.detector.runner.loaded)
        self.assertFalse(pipeline.recognizer.runner.loaded)

    def test_main_never_calls_create_stage_runners_or_load(self):
        source = (
            Path(__file__).resolve().parents[1]
            / "runtime" / "python" / "main.py"
        ).read_text()
        self.assertNotIn("create_stage_runners", source)
        self.assertNotIn(".load()", source)


if __name__ == "__main__":
    unittest.main()
