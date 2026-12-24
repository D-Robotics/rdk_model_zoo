# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Offline XFeat regression tests."""

import io
import numpy as np
import unittest
from unittest.mock import patch
import tempfile
from pathlib import Path
from samples.vision.xfeat.runtime.python import matching as xf, cli


class Board:
    model_names = ["xfeat"]
    output_names = ["keypoints", "reliability", "feats"]
    closed = 0

    def __init__(self, target):
        w, h, k = 640, 480, 64
        self.input_shapes = (
            {"image": (1, 3, h, w)}
            if target == "x5"
            else {"image_uv": (1, h // 2, w // 2, 2), "image_y": (1, h, w, 1)}
        )
        self.input_names = list(self.input_shapes)
        self.input_dtypes = {
            n: "NV12" if target == "x5" else "U8" for n in self.input_names
        }
        self.output_shapes = {n: (1, c, 60, 80) for n, c in zip(xf.NAMES, xf.CHANNELS)}
        self.output_dtypes = dict(feats="S16", keypoints="F32", reliability="F32")
        self.output_quants = {
            "feats": dict(quant_type="SCALE", scale=[0.5] * k, axis=1, zero_point=[1])
        }
        self.raw = {
            "reliability": np.ones(self.output_shapes["reliability"], np.float32),
            "feats": np.full(self.output_shapes["feats"], 5, np.int16),
            "keypoints": np.full(self.output_shapes["keypoints"], 4, np.float32),
        }

    def run(self, data):
        assert set(data["xfeat"]) == set(self.input_names)
        return {"xfeat": self.raw}

    def close(self):
        self.closed += 1


def install(case, tmp_path, target):
    from utils.py_utils import platforms, runtime

    board = Board(target)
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

    def test_partial_cleanup(self):
        tmp_path = self.tmp
        for bad in ["axis", "scale", "name", "input", "output", "dtype"]:
            with self.subTest(bad=bad):
                path, b = install(self, tmp_path, "s600")
                if bad == "axis":
                    b.output_quants["feats"]["axis"] = 2
                if bad == "scale":
                    b.output_quants["feats"]["scale"] = [0]
                if bad == "name":
                    b.output_names = ["feats"] * 2
                if bad == "input":
                    b.input_shapes["image_y"] = (1, 192, 256, 1)
                if bad == "output":
                    b.output_shapes["keypoints"] = (1, 17, 384)
                if bad == "dtype":
                    b.output_dtypes["keypoints"] = "uint8"
                with self.assertRaises(ValueError):
                    xf.XFeat(path, "s600")
                assert b.closed == 1

    def test_sessions(self):
        for target in cli.MARCH:
            with self.subTest(target=target):
                path, b = install(self, self.tmp, target)
                m = xf.XFeat(path, target)
                image = np.zeros((31, 72, 3), np.uint8)
                tensors, ctx = m.preprocess(image)
                self.assertTrue(all(t.flags.owndata for t in tensors.values()))
                self.assertEqual(sum(t.size for t in tensors.values()), 460800)
                raw = m.infer(tensors)
                self.assertTrue(all(t.flags.owndata for t in raw))
                b.raw["feats"].fill(7)
                self.assertTrue((raw[0] == 2).all())
                self.assertEqual(m.postprocess(raw, ctx)["descriptors"].shape, (0, 64))
                self.assertFalse(m.predict(image)["scores"].size)
                with self.assertRaises(ValueError):
                    m.infer({})
                b.raw.pop("feats")
                with self.assertRaises(ValueError):
                    m.infer(tensors)
                m.close()
                m.close()
                self.assertEqual(b.closed, 1)
                with self.assertRaises(RuntimeError):
                    m.infer(tensors)

    def test_cli(self):
        for arg in [
            "--max-kpts 0",
            "--min-cossim nan",
            "--ransac-thresh inf",
            "--model-path bad.hbm",
        ]:
            with self.assertRaises(ValueError):
                cli.parse_args(["--target", "x5", "--dry-run", *arg.split()])
        with (
            patch("utils.py_utils.platforms.detect_target", return_value=None),
            self.assertRaises(ValueError),
        ):
            cli.parse_args(["--dry-run"])
        with patch("sys.stdout", io.StringIO()):
            self.assertIsNone(cli.parse_args(["--list-models"]))
            self.assertIsNone(cli.parse_args(["--dry-run", "--target", "s100"]))

    def test_decode(self):
        f, k, r = [np.zeros((1, c, 60, 80), np.float32) for c in xf.CHANNELS]
        r.fill(1)
        f[0, 0] = 3
        f[0, 1] = 4
        k[0, 0, 0, 0] = 9
        k[0, 1, 0, 0] = 7
        k[0, 19, 1, 2] = k[0, 19, 1, 1] = 10
        k[0, 63, -1, -1] = 10
        k[0, 64, -1, -1] = 1000
        result = xf.decode((f, k, r), (1280, 240), 2)
        np.testing.assert_array_equal(result["keypoints"], [[22, 5], [38, 5]])
        np.testing.assert_allclose(result["descriptors"][:, :2], [[0.6, 0.8]] * 2)
        np.testing.assert_allclose(result["scores"], np.exp(10) / (64 + np.exp(10)))
        self.assertEqual(len(xf.decode((f, k, r), (640, 480))["scores"]), 3)
        f[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            xf.decode((f, k, r), (640, 480))

    def test_bilinear(self):
        grid = np.zeros((1, 60, 80), np.float32)
        grid[0, :2, :2] = [[1, 2], [3, 6]]
        np.testing.assert_array_equal(
            xf.sample(grid, np.array([0, 7.5]), np.array([0, 7.5])), [[1], [3]]
        )

    def test_mnn(self):
        d = np.eye(64, dtype=np.float32)
        a, b = d[[0, 1, 0]], d[[1, 0, 2]]
        np.testing.assert_array_equal(xf.mnn(a, b, 0.5)[0], [[0, 1], [1, 0]])
        np.testing.assert_array_equal(xf.mnn(b, a, 0.5)[0], [[0, 1], [1, 0]])
        self.assertFalse(xf.mnn(a, b[:0], 0.5)[0].size)
        self.assertFalse(xf.mnn(a, -b, 0.5)[0].size)
        self.assertIsNone(
            xf.match(
                dict(keypoints=a[:, :2], descriptors=a),
                dict(keypoints=b[:, :2], descriptors=b),
            )["homography"]
        )

    def test_cli_files_and_cleanup(self):
        import cv2
        import json
        from samples.vision.xfeat.runtime.python.main import main

        model, board = install(self, self.tmp, "s100")
        image = self.tmp / "input.png"
        cv2.imwrite(str(image), np.zeros((60, 80, 3), np.uint8))
        opts = [
            "--model-path",
            str(model),
            "--image0",
            str(image),
            "--output-dir",
            str(self.tmp),
        ]
        with patch("sys.stdout", io.StringIO()):
            main(opts + ["--no-save"])
            self.assertFalse((self.tmp / "features.json").exists())
            main(opts)
            self.assertEqual(
                json.loads((self.tmp / "features.json").read_text())["keypoints"], []
            )
            main(opts + ["--image1", str(image)])
            self.assertTrue((self.tmp / "matches.png").is_file())
            self.assertEqual(
                json.loads((self.tmp / "matches.json").read_text())["match_count"], 0
            )
            with (
                patch.object(board, "run", side_effect=RuntimeError),
                self.assertRaises(RuntimeError),
            ):
                main(opts)
        self.assertEqual(board.closed, 4)

    def test_tiled_mnn_against_ordered_reference(self):
        rng = np.random.default_rng(9)
        a = rng.normal(size=(517, 64)).astype(np.float32)
        b = rng.normal(size=(521, 64)).astype(np.float32)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        b /= np.linalg.norm(b, axis=1, keepdims=True)
        a[0] = a[516] = b[0] = b[520]
        a[1] = 0
        b[1] = 0
        dots = np.zeros((len(a), len(b)))
        for k in range(64):
            dots += a[:, k, None].astype(np.float64) * b[None, :, k]
        dots[:, 1] = dots[1, :] = -np.inf
        j = dots.argmax(1)
        i = np.flatnonzero(dots.argmax(0)[j] == np.arange(len(a)))
        indices, scores = xf.mnn(a, b, -1)
        np.testing.assert_array_equal(indices, np.column_stack([i, j[i]]))
        np.testing.assert_array_equal(scores, dots[i, j[i]])
        # A one-ULP change to a small component creates a near tie in the dot product.
        a = np.array([[1.0, 1.0e-5]], np.float32)
        b = np.repeat(a, 2, axis=0)
        b[1, 1] += np.float32(5e-11)
        np.testing.assert_array_equal(xf.mnn(a, b, 1.0)[0], [[0, 1]])
