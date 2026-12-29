# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline SimCC regression tests."""

import io
import numpy as np
import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
from samples.vision.rtmpose.runtime.python import pose, cli


class Board:
    model_names = ["pose"]
    output_names = ["simcc_y", "simcc_x"]
    closed = 0

    def __init__(self, target, variant):
        w, h, k = cli.PROFILES[variant]
        self.input_shapes = (
            {"image": (1, 3, h, w)}
            if target == "x5"
            else {"image_uv": (1, h // 2, w // 2, 2), "image_y": (1, h, w, 1)}
        )
        self.input_names = list(self.input_shapes)
        self.input_dtypes = {
            n: "NV12" if target == "x5" else "U8" for n in self.input_names
        }
        self.output_shapes = {
            n: (1, k, 2 * size) + ((1,) if target == "x5" else ())
            for n, size in zip(pose.NAMES, (w, h))
        }
        self.output_dtypes = dict(simcc_x="S16", simcc_y="F32")
        self.output_quants = {
            "simcc_x": dict(quant_type="SCALE", scale=[0.5] * k, axis=1, zero_point=[1])
        }
        self.raw = {
            "simcc_x": np.full(self.output_shapes["simcc_x"], 5, np.int16),
            "simcc_y": np.full(self.output_shapes["simcc_y"], 4, np.float32),
        }

    def run(self, data):
        assert set(data["pose"]) == set(self.input_names)
        return {"pose": self.raw}

    def close(self):
        self.closed += 1


def install(case, tmp_path, target, variant):
    from utils.py_utils import platforms, runtime

    board = Board(target, variant)
    case.use_patch(patch.object(platforms, "detect_target", lambda: target))
    case.use_patch(
        patch.object(runtime, "_default_runtime_factory", lambda: lambda path: board)
    )
    model = tmp_path / ("test.bin" if target == "x5" else "test.hbm")
    model.touch()
    return model, board


class Tests(unittest.TestCase):
    def use_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_geometry(self):
        for variant in cli.PROFILES:
            with self.subTest(variant=variant):
                w, h, k = cli.PROFILES[variant]
                image = np.zeros((157, 311, 3), np.uint8)
                crop, ctx = pose.crop_roi(image, (30, 10, 230, 110), variant)
                assert crop.shape == (h, w, 3)
                x, y = [np.zeros((1, k, 2 * n), np.float32) for n in (w, h)]
                x[:, :, w : w + 2] = 2
                y[:, :, h] = 1
                result = pose.decode((x, y), ctx, variant)
                np.testing.assert_array_equal(result, np.tile([130, 60, 1], (k, 1)))
                x[0, 0, 0] = np.nan
                with self.assertRaises(ValueError):
                    pose.decode((x, y), ctx, variant)

    def test_reject(self):
        for bad in [
            "--bbox 1,2,1,9",
            "--bbox nan,0,1,2",
            "--score-thres inf",
            "--score-thres -1",
            "--model-path bad.hbm",
            "--bbox []",
            "--bbox [[1,2,3]]",
        ]:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    cli.parse_args(["--dry-run", "--target", "x5", *bad.split()])

    def test_preview(self):
        tmp_path = self.tmp
        from utils.py_utils import platforms

        self.use_patch(patch.object(platforms, "detect_target", lambda: None))
        with self.assertRaises(ValueError):
            cli.parse_args(["--dry-run"])
        with patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
            cli.parse_args(["--target", "x3"])
        assert cli.parse_args(["--list-models"]) is None
        path = tmp_path / "boxes.json"
        path.write_text("[[0,1,2,3],[5,5,9,9]]")
        assert cli.boxes(str(path)) == [(0, 1, 2, 3), (5, 5, 9, 9)]
        assert (
            cli.parse_args(["--target", "s100p", "--bbox", str(path), "--dry-run"])
            is None
        )

    def test_boundaries(self):
        x = np.full((1, 21, 512), -3, np.float32)
        y = x.copy()
        y[:, :, -1] = -2
        r = pose.decode((x, y), (1.5, -2, 5), "hand-21")
        np.testing.assert_array_equal(r[0], [-2, 388.25, -3])
        with self.assertRaises(ValueError):
            pose.decode((x[:, :, :511], y), (1.0, 0, 0), "hand-21")
        image = np.full((80, 160, 3), 255, np.uint8)
        crop, ctx = pose.crop_roi(image, None, "hand-21")
        assert ctx == (0.78125, -20, -60)
        assert crop[0, 0, 0] == 0 and crop[128, 128, 0] == 255
        with self.assertRaises(ValueError):
            pose.crop_roi(image[:, :, 0], None, "body-17")

    def test_stages(self):
        tmp_path = self.tmp
        for target in cli.MARCH:
            with self.subTest(target=target):
                for variant in cli.PROFILES:
                    with self.subTest(variant=variant):
                        path, board = install(self, tmp_path, target, variant)
                        m = pose.RTMPose(path, target, variant)
                        image = np.zeros((101, 225, 3), np.uint8)
                        tensors, ctx = m.preprocess(image)
                        assert all(t.flags.owndata for t in tensors.values())
                        raw = m.infer(tensors)
                        assert all(t.flags.owndata for t in raw)
                        result = m.postprocess(raw, ctx)
                        assert (result[:, 2] == 2).all()
                        np.testing.assert_array_equal(result, m.predict(image))
                        board.raw["simcc_y"].fill(-1)
                        assert (raw[1] == 4).all()
                        with self.assertRaises(ValueError):
                            m.infer({})
                        board.raw.pop("simcc_x")
                        with self.assertRaises(ValueError):
                            m.infer(tensors)
                        m.close()
                        m.close()
                        assert board.closed == 1
                        with self.assertRaises(RuntimeError):
                            m.infer(tensors)

    def test_partial_cleanup(self):
        tmp_path = self.tmp
        for bad in ["axis", "scale", "name", "input", "output", "dtype"]:
            with self.subTest(bad=bad):
                path, b = install(self, tmp_path, "s600", "body-17")
                if bad == "axis":
                    b.output_quants["simcc_x"]["axis"] = 2
                if bad == "scale":
                    b.output_quants["simcc_x"]["scale"] = [0]
                if bad == "name":
                    b.output_names = ["simcc_x"] * 2
                if bad == "input":
                    b.input_shapes["image_y"] = (1, 192, 256, 1)
                if bad == "output":
                    b.output_shapes["simcc_y"] = (1, 17, 384)
                if bad == "dtype":
                    b.output_dtypes["simcc_y"] = "uint8"
                with self.assertRaises(ValueError):
                    pose.RTMPose(path, "s600")
                assert b.closed == 1
