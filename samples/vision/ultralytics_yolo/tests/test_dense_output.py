# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Check NV12 transport, layout conversion and postprocessing without a model."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from samples.vision.ultralytics_yolo.runtime.python.dense_output import DenseOutput, semantic_map


class DenseOutputTest(unittest.TestCase):
    def test_both_layouts_and_tie_break(self):
        x = np.zeros((1, 19, 80, 80), np.float32)
        x[0, 7, :, 20:] = 1
        x[0, 8] = x[0, 7]
        ref = cv2.resize(x[0].transpose(1, 2, 0), (640, 640)).argmax(2)
        for logits in (x, x.transpose(0, 2, 3, 1)):
            np.testing.assert_array_equal(semantic_map(logits, 19), ref)
        with self.assertRaises(ValueError):
            semantic_map(x, 150)

    def test_nv12_and_l2(self):
        for target in ("x5", "s100", "s100p", "s600"):
            shapes = ({"images": (1, 3, 448, 448)} if target == "x5" else
                      {"images_y": (1, 448, 448, 1), "images_uv": (1, 224, 224, 2)})
            fake = SimpleNamespace(
                model_names=["encoder"], input_names=list(shapes), input_shapes=shapes,
                input_dtypes={name: np.uint8 for name in shapes},
                output_names=["features"], output_shapes={"features": (1, 512)},
                output_dtypes={"features": np.float32},
            )
            with patch("samples.vision.ultralytics_yolo.runtime.python.dense_output.RuntimeSession") as session:
                session.return_value.runtime = fake
                vector = np.ones((1, 512), np.float32)
                session.return_value.run.return_value = {"encoder": {"features": vector}}
                model = DenseOutput("encoder", target)
                output = model.predict(np.zeros((128, 64, 3), np.uint8))
                self.assertAlmostEqual(float(np.linalg.norm(output)), 1, places=6)
                tensors = session.return_value.run.call_args.args[0]["encoder"]
                self.assertEqual(set(tensors), set(shapes))
                self.assertEqual(sum(t.nbytes for t in tensors.values()), 448 * 448 * 3 // 2)
                vector.fill(0)
                with self.assertRaises(ValueError):
                    model.postprocess({"encoder": {"features": vector}})
