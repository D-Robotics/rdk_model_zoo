"""SDK-free tests using the public RuntimeSession adapter."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np

from samples.vision.hand_landmark.runtime.python import pipeline as p
from samples.vision.hand_landmark.runtime.python import cli


def fake(stage, x5):
    d = stage.size
    inputs = (
        {"image": (1, 3, d, d)}
        if x5
        else {"image_uv": (1, d // 2, d // 2, 2), "image_y": (1, d, d, 1)}
    )
    shapes = {
        key: shape + (1,) * (4 - len(shape)) if x5 else shape
        for key, shape in stage.outputs.items()
    }
    raw = {k: np.zeros(v, np.float32) for k, v in shapes.items()}
    strides = {}
    if d == 192:
        if not x5:
            raw["regressors"] = np.zeros((1, 2016, 32), np.float32)
            strides["regressors"] = (258048, 128, 4)
        raw["classificators"].fill(-10)
        raw["classificators"][0, 1] = 4
        raw["regressors"][0, 1].reshape(-1)[:10] = [60, 90, 30, 30, 0, 0, 0, 0, -5, -8]
    else:
        raw["hand_flag"].fill(0.9)
        raw["handedness"].fill(0.8)
    return SimpleNamespace(
        model_names=["graph"],
        input_names=list(inputs),
        input_shapes=inputs,
        input_dtypes=dict.fromkeys(inputs, "nv12" if x5 else "uint8"),
        output_names=list(reversed(shapes)),
        output_shapes=shapes,
        output_strides=strides,
        output_dtypes=dict.fromkeys(shapes, "float32"),
        run=Mock(return_value={"graph": raw}),
        close=Mock(),
    )


class Runtime(unittest.TestCase):
    def test_four_boards(self):
        for target in cli.TARGETS:
            x5 = target == "x5"
            palm, hand = fake(p.PalmDetector, x5), fake(p.HandLandmark, x5)
            with self.subTest(
                target=target
            ), tempfile.TemporaryDirectory() as folder, patch(
                "utils.py_utils.platforms.detect_target", return_value=target
            ), patch(
                "utils.py_utils.runtime._default_runtime_factory",
                return_value=Mock(side_effect=[palm, hand]),
            ):
                path = Path(folder) / ("model.bin" if x5 else "model.hbm")
                path.touch()
                model = p.HandPipeline(path, path, target)
                image = np.zeros((225, 319, 3), np.uint8)
                result = model.predict(image)
                self.assertEqual(result[0]["label"], "Right")
                for graph, d in ((palm, 192), (hand, 224)):
                    tensors = graph.run.call_args.args[0]["graph"]
                    self.assertEqual(
                        sum(t.size for t in tensors.values()), d * d * 3 // 2
                    )
                    self.assertEqual(set(tensors), set(graph.input_names))
                inputs, ctx = model.palm.preprocess(image)
                roi = model.palm.postprocess(model.palm.infer(inputs), ctx)[0]
                inputs, ctx = model.landmark.preprocess(image, roi)
                self.assertEqual(
                    result,
                    [model.landmark.postprocess(model.landmark.infer(inputs), ctx)],
                )
                model.close()
                model.close()
                palm.close.assert_called_once()
                hand.close.assert_called_once()

    def test_reject_metadata_and_release(self):
        palm, hand = fake(p.PalmDetector, True), fake(p.HandLandmark, True)
        hand.output_dtypes["hand_flag"] = "int8"
        with tempfile.TemporaryDirectory() as folder, patch(
            "utils.py_utils.platforms.detect_target", return_value="x5"
        ), patch(
            "utils.py_utils.runtime._default_runtime_factory",
            return_value=Mock(side_effect=[palm, hand]),
        ):
            path = Path(folder) / "a.bin"
            path.touch()
            with self.assertRaisesRegex(ValueError, "hand_flag"):
                p.HandPipeline(path, path, "x5")
            palm.close.assert_called_once()
            hand.close.assert_called_once()
            with self.assertRaisesRegex(ValueError, "mismatch"):
                p.HandPipeline(None, path, "s100")

    def test_skip_palm(self):
        hand = fake(p.HandLandmark, False)
        with tempfile.TemporaryDirectory() as folder, patch(
            "utils.py_utils.platforms.detect_target", return_value="s600"
        ), patch(
            "utils.py_utils.runtime._default_runtime_factory",
            return_value=Mock(return_value=hand),
        ):
            path = Path(folder) / "a.hbm"
            path.touch()
            model = p.HandPipeline(None, path, "s600")
            self.assertEqual(
                model.predict(np.zeros((40, 60, 3), np.uint8), hand_thres=1), []
            )
            hand.run.assert_called_once()
            model.close()
