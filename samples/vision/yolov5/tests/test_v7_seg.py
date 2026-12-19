# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from samples.vision.yolov5.evaluator.eval_v7_seg import predictor
from samples.vision.yolov5.runtime.python.segmentation import decode, letterbox


class PackedSegmentation(unittest.TestCase):
    def setUp(self):
        self.outputs = {g: np.full((1, g, g, 351), -80, np.float32) for g in (20, 40, 80)}
        self.outputs["proto"] = np.ones((1, 160, 160, 32), np.float32)
        self.geometry = (0, 0, 640, 640, 640, 640)

    def test_packed_second_anchor_and_signed_mask(self):
        row = self.outputs[80][0, 10, 12, 117:234]
        row[:5] = 0
        row[12] = 0
        row[85:] = 1
        boxes, scores, labels, masks = decode(self.outputs, self.geometry)
        np.testing.assert_allclose(boxes, [[92, 69, 108, 99]])
        np.testing.assert_allclose(scores, [.25])
        self.assertEqual(labels.tolist(), [7])
        self.assertEqual(masks[0].shape, (30, 16))
        self.assertTrue(masks[0].all())
        row[85:] = -1
        self.assertFalse(decode(self.outputs, self.geometry)[3][0].any())

    def test_mask_sampling_uses_board_interpolation_grid(self):
        row = self.outputs[80][0, 10, 12, 117:234]
        row[:5] = 0
        row[12] = 0
        row[85:] = 0
        row[85] = 2  # Objectness 0.5 gives the first prototype unit weight.
        proto = self.outputs["proto"]
        proto[:, :, :23, 0] = np.log(.153 / .847)
        proto[:, :, 23:, 0] = np.log(.653 / .347)
        boxes, _, _, masks = decode(self.outputs, (0, 0, 640, 640, 500, 500))
        self.assertEqual(int(boxes[0, 0]), 71)
        # Source x=72 maps to 22.7, rounded to 22 + 22/32 on the board.
        # Interpolating at 22.7 instead would cross the 0.5 mask threshold.
        self.assertFalse(masks[0][:, 1].any())
        self.assertTrue(masks[0][:, 2].all())

    def test_empty_and_invalid_heads(self):
        self.assertEqual(decode(self.outputs, self.geometry)[0].shape, (0, 4))
        self.outputs[20][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            decode(self.outputs, self.geometry)
        self.outputs[20] = self.outputs[40]
        with self.assertRaises(ValueError):
            decode(self.outputs, self.geometry)

    def test_odd_padding(self):
        image, geo = letterbox(np.zeros((319, 640, 3), np.uint8))
        self.assertEqual(geo, (0, 160, 640, 319, 640, 319))
        self.assertTrue((image[:160] == 114).all())
        self.assertTrue((image[479:] == 114).all())

    def test_invalid_decode_parameters(self):
        for frame in (None, np.empty((0, 1, 3), np.uint8), np.zeros((1, 1, 3)), np.zeros((2, 2), np.uint8)):
            with self.assertRaises(ValueError):
                letterbox(frame)
        for geometry in ((), (0, 0, 0, 640, 640, 640), (1, 0, 640, 640, 640, 640)):
            with self.assertRaises(ValueError):
                decode(self.outputs, geometry)
        for field in ("score", "nms"):
            for value in (-.01, 1.01, np.nan, True):
                with self.assertRaisesRegex(ValueError, field):
                    decode(self.outputs, self.geometry, **{field: value})

    @patch("utils.py_utils.runtime.RuntimeSession")
    def test_standalone_board_inputs(self, session_type):
        frame = np.zeros((320, 640, 3), np.uint8)
        for target in ("x5", "s100", "s100p", "s600"):
            with self.subTest(target=target):
                shapes = ({"image": (1, 3, 640, 640)} if target == "x5" else
                          {"uv": (1, 320, 320, 2), "y": (1, 640, 640, 1)})
                session = session_type.return_value
                session.reset_mock()
                session.runtime = SimpleNamespace(
                    model_names=["seg"], input_names={"seg": list(shapes)},
                    input_shapes={"seg": shapes}, input_dtypes={"seg": dict.fromkeys(shapes, "uint8")},
                )
                session.run.return_value = {"seg": self.outputs}
                predict = predictor(SimpleNamespace(backend=target, model="artifact"))
                session_type.assert_called_with("artifact", target=target)
                session.load.assert_called_once_with()
                self.assertEqual(predict(frame)[0].shape, (0, 4))
                session.run.assert_called_once()
                inputs = session.run.call_args.args[0]["seg"]
                self.assertEqual(set(inputs), set(shapes))
                for name, tensor in inputs.items():
                    self.assertEqual(tensor.dtype, np.uint8)
                    self.assertEqual(tensor.shape, (614400,) if target == "x5" else shapes[name])

    @patch("utils.py_utils.runtime.RuntimeSession")
    def test_invalid_board_model_count(self, session_type):
        session = session_type.return_value
        for names in ([], ["a", "b"]):
            session.runtime = SimpleNamespace(model_names=names)
            with self.assertRaisesRegex(ValueError, "standalone"):
                predictor(SimpleNamespace(backend="s600", model="artifact"))
        session.run.assert_not_called()
