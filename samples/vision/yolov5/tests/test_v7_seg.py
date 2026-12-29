# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
import io
import json
import tempfile
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from samples.vision.yolov5.runtime.python.segmentation import decode, letterbox, YOLOv5Segmentation


class PackedSegmentation(unittest.TestCase):
    def setUp(self):
        self.outputs = {g: np.full((1, g, g, 351), -80, np.float32) for g in (20, 40, 80)}
        self.outputs["proto"] = np.ones((1, 160, 160, 32), np.float32)
        self.geometry = (0, 0, 640, 640, 640, 640)

    def test_float32_anchor_scaling_before_nms(self):
        # Shared with the native fixture. Preserve rounding after the square.
        row = self.outputs[80][0, 4, 40, 234:]
        row[:] = 0
        row[3] = np.log(4)
        row[4] = row[8] = 8
        boxes, _, _, _ = decode(self.outputs, self.geometry)
        scale = np.float32(1.6)
        half_height = (scale * scale) * np.float32(23) / 2
        self.assertEqual(boxes[0, 1], 36 - half_height)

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

    def fake_runtime(self, target, outputs, quants=None):
        inputs = ({"image": (1, 3, 640, 640)} if target == "x5" else
                  {"uv": (1, 320, 320, 2), "y": (1, 640, 640, 1)})
        return SimpleNamespace(
            model_names=["seg"], input_names={"seg": list(inputs)},
            input_shapes={"seg": inputs}, input_dtypes={"seg": dict.fromkeys(inputs, "uint8")},
            output_names={"seg": list(outputs)},
            output_shapes={"seg": {k: v.shape for k, v in outputs.items()}},
            output_dtypes={"seg": {k: str(v.dtype) for k, v in outputs.items()}},
            output_quants={"seg": quants or {}},
        )

    @patch("utils.py_utils.runtime.RuntimeSession")
    def test_nv12_input_contract(self, session_type):
        outputs = {str(k): v for k, v in self.outputs.items()}
        session = session_type.return_value
        runtime = session.runtime = self.fake_runtime("s100", outputs)
        frame = np.zeros((640, 640, 3), np.uint8)
        shapes = {"images_uv": (1, 320, 320, 2), "images_y": (1, 640, 640, 1)}
        runtime.input_names["seg"] = list(shapes)
        runtime.input_shapes["seg"] = shapes
        runtime.input_dtypes["seg"] = dict.fromkeys(shapes, "uint8")
        split = YOLOv5Segmentation("artifact", target="s100").preprocess(frame).tensors
        for name, shape in shapes.items():
            self.assertEqual(split[name].shape, shape)

        runtime.input_shapes["seg"]["images_uv"] = (1, 320, 640, 1)
        with self.assertRaises(ValueError):
            YOLOv5Segmentation("artifact", target="s100")
        runtime = session.runtime = self.fake_runtime("x5", outputs)
        runtime.input_dtypes["seg"]["image"] = "nv12"
        packed = YOLOv5Segmentation("artifact", target="x5").preprocess(frame).tensors
        np.testing.assert_array_equal(packed["image"], np.concatenate(
            (split["images_y"].ravel(), split["images_uv"].ravel())))
        runtime.input_dtypes["seg"]["image"] = "float32"
        with self.assertRaises(ValueError):
            YOLOv5Segmentation("artifact", target="x5")
        session.run.assert_not_called()

    @patch("utils.py_utils.runtime.RuntimeSession")
    def test_standalone_board_inputs(self, session_type):
        frame = np.zeros((320, 640, 3), np.uint8)
        row = self.outputs[80][0, 35, 12, 117:234]
        row[:5] = 0
        row[12] = 0
        row[85:] = 1
        for target in ("x5", "s100", "s100p", "s600"):
            with self.subTest(target=target):
                # Names and order differ from the exporter; X5 has an extra singleton axis.
                outputs = {f"tensor_{i}": value for i, value in enumerate(reversed(list(self.outputs.values())))}
                quants = {}
                if target == "x5":
                    outputs = {k: v[:, None] for k, v in outputs.items()}
                else:
                    outputs = {k: (v * 10 + 3).astype(np.int16) for k, v in outputs.items()}
                    quants = {name: SimpleNamespace(quant_type="SCALE", scale=np.full(value.shape[-1], .1, np.float32),
                                                       zero_point=np.array([3]), axis=3)
                              for name, value in outputs.items()}
                session = session_type.return_value
                session.reset_mock()
                session.runtime = self.fake_runtime(target, outputs, quants)
                session.run.return_value = {"seg": outputs}
                model = YOLOv5Segmentation("artifact", target=target, score_thres=.001, nms_thres=.6)
                session_type.assert_called_with("artifact", target=target)
                session.load.assert_called_once_with()
                prepared = model.preprocess(frame)
                native = model.infer(prepared.tensors)
                result = model.postprocess(native, prepared.context)
                composed = model.predict(frame)
                expected = decode(self.outputs, letterbox(frame)[1])
                for actual in (result, composed):
                    np.testing.assert_allclose(actual.boxes, expected.boxes)
                    np.testing.assert_allclose(actual.scores, expected.scores)
                    np.testing.assert_array_equal(actual.class_ids, expected.class_ids)
                    np.testing.assert_array_equal(actual.masks[0], expected.masks[0])
                session.run.assert_called()
                inputs = session.run.call_args.args[0]["seg"]
                shapes = session.runtime.input_shapes["seg"]
                self.assertEqual(set(inputs), set(shapes))
                for name, tensor in inputs.items():
                    self.assertEqual(tensor.dtype, np.uint8)
                    self.assertEqual(tensor.shape, (614400,) if target == "x5" else shapes[name])
                native[next(iter(native))].fill(0)
                self.assertNotEqual(next(iter(outputs.values())).sum(), 0)

    @patch("utils.py_utils.runtime.RuntimeSession")
    def test_invalid_metadata_before_run(self, session_type):
        outputs = {str(k): v for k, v in self.outputs.items()}
        session = session_type.return_value
        for target in ("x5", "s100", "s100p", "s600"):
            session.runtime = self.fake_runtime(target, outputs)
            session.runtime.output_shapes["seg"]["20"] = (1, 20, 351, 20)
            with self.assertRaisesRegex(ValueError, "unique"):
                YOLOv5Segmentation("artifact", target=target)
            session.runtime = self.fake_runtime(target, outputs)
            session.runtime.output_dtypes["seg"]["20"] = "int16"
            with self.assertRaisesRegex(ValueError, "SCALE"):
                YOLOv5Segmentation("artifact", target=target)
        session.run.assert_not_called()

    @patch("utils.py_utils.runtime.RuntimeSession")
    def test_empty_board_predictor(self, session_type):
        session = session_type.return_value
        outputs = {str(k): v for k, v in self.outputs.items()}
        session.runtime = self.fake_runtime("s100", outputs)
        session.run.return_value = {"seg": outputs}
        model = YOLOv5Segmentation("artifact", target="s100")
        result = model.predict(np.zeros((320, 640, 3), np.uint8))
        self.assertEqual(result.boxes.shape, (0, 4))
        self.assertEqual(result.masks, [])

    def test_limit_and_invalid_max_det(self):
        for n in (0, -1, 1.5, True):
            with self.assertRaisesRegex(ValueError, "max_det"):
                decode(self.outputs, self.geometry, max_det=n)
        for x in (10, 30, 50):
            self.outputs[80][0, 10, x, :5] = 0
            self.outputs[80][0, 10, x, 5] = 0
            self.outputs[80][0, 10, x, 85:] = 1
        self.assertEqual(len(decode(self.outputs, self.geometry, max_det=2).masks), 2)

    def test_ties_and_padding_do_not_consume_limit(self):
        for y, x in ((5, 10), (35, 10), (35, 30)):
            row = self.outputs[80][0, y, x, :117]
            row[:5] = 0
            row[5] = 0
            row[85:] = 1
        # First anchor lies in the padding; the next two have equal confidence.
        boxes, _, _, _ = decode(self.outputs, (0, 160, 640, 320, 640, 320), max_det=1)
        self.assertEqual(boxes.shape, (1, 4))
        self.assertAlmostEqual(float(boxes[0, 0]), 79)

    @patch("utils.py_utils.runtime.RuntimeSession")
    def test_cli_manual_modes_and_board_entry(self, session_type):
        from samples.vision.yolov5.runtime.python.main import main

        for target in ("x5", "s100", "s100p", "s600"):
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["--task", "segment", "--target", target, "--dry-run"]), 0)
            result = json.loads(stdout.getvalue())
            self.assertEqual(result["max_det"], 100)
            self.assertEqual(result["resize_type"], 1)
            self.assertEqual(Path(result["model_path"]).parent.name, target)
            self.assertEqual(result["board_status"], "not-run")
        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(["--task", "seg", "--list-models"]), 0)
        self.assertEqual(len(stdout.getvalue().splitlines()), 20)
        for args in (["--max-det", "0"], ["--resize-type", "0"], ["--variant", "s-v2.0"]):
            with redirect_stderr(io.StringIO()):
                self.assertEqual(main(["--task", "segment", "--target", "s100", "--dry-run", *args]), 2)
        session_type.assert_not_called()
        outputs = {str(k): v for k, v in self.outputs.items()}
        row = outputs["80"][0, 35, 12, :117]
        row[:5] = 1
        row[5] = 1
        row[85:] = 1
        session = session_type.return_value
        session.runtime = self.fake_runtime("s100", outputs)
        session.runtime.set_scheduling_params = lambda **kwargs: None
        session.run.return_value = {"seg": outputs}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "annotated.jpg"
            args = ["--task", "seg", "--target", "s100", "--model-path", "artifact",
                    "--img-save-path", str(output)]
            with redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main([*args, "--no-save"]), 0)
            self.assertFalse(output.exists())
            payload = json.loads(stdout.getvalue())
            self.assertEqual(len(payload["mask_shapes"]), 1)
            self.assertGreater(payload["mask_pixels"][0], 0)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
            self.assertTrue(output.is_file())
