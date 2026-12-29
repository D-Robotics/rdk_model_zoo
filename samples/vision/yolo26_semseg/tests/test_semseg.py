# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Validate real NV12 binding with synthetic SDK descriptors."""

from types import SimpleNamespace
from unittest import TestCase, mock
import numpy as np
from samples.vision.yolo26_semseg.runtime.python import semseg


class Fake:
    """Provide named tensors with the physical board input layouts."""

    def __init__(self, path, target):
        self.closed = False
        inputs = (
            {"images": (1, 3, 640, 640)}
            if target == "x5"
            else {"y": (1, 640, 640, 1), "uv": (1, 320, 320, 2)}
        )
        self.runtime = SimpleNamespace(
            model_names=["m"],
            input_names=list(inputs),
            input_shapes=inputs,
            input_dtypes=dict.fromkeys(inputs, np.uint8),
            output_names=["o"],
            output_shapes={"o": (1, 150, 80, 80)},
            output_dtypes={"o": np.float32},
        )

    def load(self):
        pass

    def run(self, inputs):
        assert sum(t.size for t in inputs["m"].values()) == 640 * 960
        raw = np.zeros((1, 150, 80, 80), self.runtime.output_dtypes["o"])
        raw[:, 0] = 2
        raw[:, 149] = 1
        if self.runtime.output_shapes["o"][-1] == 150:
            raw = raw.transpose(0, 2, 3, 1).copy()
        return {"m": {"o": raw}}

    def close(self):
        self.closed = True


class Pipeline(TestCase):
    def test_all_boards(self):
        for target in ("x5", "s100", "s100p", "s600"):
            for chw in (True, False):
                session = Fake("", target)
                m = session.runtime
                if not chw:
                    m.output_shapes["o"] = (1, 80, 80, 150)
                if target != "x5":
                    m.output_dtypes["o"] = np.int16
                    m.output_quants = {
                        "o": SimpleNamespace(
                            quant_type="SCALE",
                            axis=1 if chw else 3,
                            scale=[1] * 149 + [3],
                            zero_point=[0],
                        )
                    }
                with mock.patch.object(semseg, "RuntimeSession", return_value=session):
                    model = semseg.YOLO26SemSeg("fake", target)
                    result = model.predict(np.zeros((101, 333, 3), np.uint8))
                    self.assertEqual(result.canvas.shape, (640, 640))
                    self.assertEqual(result.labels.shape, (101, 333))
                    self.assertEqual(result.overlay.shape, (101, 333, 3))
                    self.assertTrue(
                        np.all(result.canvas == (0 if target == "x5" else 149))
                    )
                    model.close()
                    self.assertTrue(session.closed)

    def test_geometry(self):
        canvas, roi = semseg.letterbox(np.zeros((101, 333, 3), np.uint8))
        self.assertEqual(canvas[roi].shape, (195, 640, 3))
        self.assertEqual(canvas[221, 0, 0], 114)
        np.testing.assert_array_equal(semseg.letterbox(canvas)[0], canvas)
        for a in [
            None,
            np.zeros((2, 2, 3)),
            np.zeros((2, 2), np.uint8),
            np.zeros((2, 0, 3), np.uint8),
        ]:
            with self.assertRaises(ValueError):
                semseg.letterbox(a)

    def test_ties(self):
        self.assertFalse(
            semseg.semantic_map(np.ones((1, 80, 80, 150), np.float32)).any()
        )
