# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest


class StereoCaptureTest(unittest.TestCase):
    def test_siamese_layout(self):
        import numpy as np
        from samples.vision.ultralytics_yolo.runtime.python.stereo_output import full_output

        raw = np.arange(14 * 9828, dtype=np.float32).reshape(1, 14, 9828)
        with self.assertRaises(ValueError):
            full_output(raw)
        for view in (raw, raw[:, :, None], raw.transpose(0, 2, 1)[:, None]):
            np.testing.assert_array_equal(full_output(view, siamese=True), raw)
        with self.assertRaises(ValueError):
            full_output(np.zeros((1, 84, 9828), np.float32), siamese=True)
        raw[0, 13, 0] = np.nan
        with self.assertRaises(ValueError):
            full_output(raw, siamese=True)

    def test_camera_export(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from samples.vision.ultralytics_yolo.evaluator.eval_yolo_s3d import write_camera

        calib = dict(fx=700, fy=701, cx=620, cy=190, baseline=.54)
        grid = np.linspace(-1, 4, 64, dtype=np.float32)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_camera(root, "000001", calib, grid)
            write_camera(root, "legacy", calib, (1.1, 0, 3), siamese=True)
            np.testing.assert_array_equal(np.loadtxt(root / "legacy.camera"), [*calib.values(), 1.1, 0, 3])
            with self.assertRaises(ValueError):
                write_camera(root, "invalid", calib, grid, siamese=True)
            np.testing.assert_array_equal(np.loadtxt(root / "000001.camera"), [*calib.values(), *grid])
            with self.assertRaises(FileExistsError):
                write_camera(root, "000001", calib, grid)
            with self.assertRaises(ValueError):
                write_camera(root, "bad", calib, grid[::-1])
            with self.assertRaises(ValueError):
                write_camera(root, "bad", dict(calib, baseline=0), grid)

    def test_capture_identity(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        from samples.vision.ultralytics_yolo.evaluator.eval_yolo_s3d import read_capture

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "000001.npz"
            np.savez_compressed(path, model_sha256="a" * 64, backend="x5", inputs=["l", "r"],
                                raw=np.zeros((1, 84, 9828), np.float32))
            _, identity = read_capture(path, ["l", "r"], None)
            self.assertEqual(identity, ("x5", "a" * 64))
            with self.assertRaises(ValueError):
                read_capture(path, ["r", "l"], identity)
            with self.assertRaises(ValueError):
                read_capture(path, ["l", "r"], ("s600", "a" * 64))

    def test_stereo_transport(self):
        import numpy as np
        from types import SimpleNamespace
        from samples.vision.ultralytics_yolo.conversion.stereo_image import stereo_canvas
        from samples.vision.ultralytics_yolo.runtime.python.stereo_output import bind_pair, full_output

        left = np.full((375, 1242, 3), [1, 2, 3], np.uint8)
        canvas = stereo_canvas(left, left + 3)
        self.assertEqual(canvas[3, 0].tolist(), [3, 2, 1, 6, 5, 4])
        self.assertTrue((canvas[2] == 114).all())
        with self.assertRaises(ValueError):
            full_output(np.zeros((1, 81, 9828), np.float32))
        for target in ("x5", "s100", "s100p", "s600"):
            shapes = {}
            for side in ("left_img", "right_img"):
                if target == "x5":
                    shapes[side] = (1, 3, 384, 1248)
                else:
                    shapes[side + "_y"] = (1, 384, 1248, 1)
                    shapes[side + "_uv"] = (1, 192, 624, 2)
            meta = SimpleNamespace(model_name="s3d", input_shapes=shapes, input_names=list(reversed(shapes)),
                                   input_dtypes={name: np.uint8 for name in shapes})
            bindings = bind_pair(meta, target)
            self.assertTrue(all(name.startswith("left_img") for name in bindings[0].roles.values()))
            self.assertTrue(all(name.startswith("right_img") for name in bindings[1].roles.values()))
