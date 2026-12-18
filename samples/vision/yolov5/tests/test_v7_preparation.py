# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import yaml

from samples.vision.yolov5.conversion.prepare_native import PROFILES
from samples.vision.yolov5.conversion.prepare_s import configure


class V7Preparation(unittest.TestCase):
    def test_distinct_pinned_checkpoints(self):
        profiles = [PROFILES[size + "-v7.0"] for size in "nsmlx"]
        self.assertEqual(len({commit for commit, _ in profiles}), 1)
        self.assertEqual(len({sha for _, sha in profiles}), 5)
        for _, digest in profiles:
            self.assertRegex(digest, "^[0-9a-f]{64}$")

    def test_s_configs(self):
        recipes = Path(__file__).resolve().parents[1] / "conversion/recipes"
        template, = recipes.glob("n_v7*.yaml")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = root / "input.onnx"
            graph.write_bytes(b"fixture")
            (root / "calibration-manifest.json").write_text("{}")
            for target, march in zip(("s100", "s100p", "s600"), ("nash-e", "nash-m", "nash-p")):
                for size in (*"nsmlx", "yolov3", "yolov3-tiny", "yolov3-spp"):
                    family = size if size.startswith("yolov3") else f"yolov5{size}"
                    self.assertIn(f"{size}-v7.0", PROFILES)
                    output = root / f"{target}-{size}.yaml"
                    configure(SimpleNamespace(template=template, onnx=graph, calibration=root, working=root,
                                              output=output, target=target, variant=f"{size}-v7.0"))
                    cfg = yaml.safe_load(output.read_text())
                    self.assertEqual(cfg["model_parameters"]["march"], march)
                    self.assertTrue(cfg["model_parameters"]["output_model_file_prefix"].startswith(
                        f"{family}_tag_v7.0_native_640x640_"))
                    self.assertEqual(cfg["input_parameters"]["input_type_rt"], "nv12")

    def test_yolov3_tiny_anchor_order(self):
        import numpy as np
        from samples.vision.yolov5.evaluator.v7_predictor import postprocess
        heads = {str(n): np.full((1, n, n, 255), -40., np.float32) for n in (20, 40)}
        heads["20"][0, 10, 10, :6] = 0
        boxes, scores, ids = postprocess(heads, (640, 640), .2, .7, v3="tiny")
        np.testing.assert_allclose(boxes, [[295.5, 295, 376.5, 377]])
        np.testing.assert_allclose(scores, [.25])
        self.assertEqual(ids.tolist(), [0])
        for v in ("base", "spp"):
            with self.assertRaises(ValueError):
                postprocess(heads, (640, 640), .2, .7, v3=v)
        with self.assertRaises(ValueError):
            postprocess(heads, (640, 640), .2, .7, v3="tiny", p6=True)

    def test_v7_classwise_heads(self):
        import numpy as np
        from samples.vision.yolov5.evaluator.v7_predictor import SHAPES, postprocess
        heads = {str(i): np.full(s, -40., np.float32) for i, s in enumerate(SHAPES)}
        self.assertEqual(len(postprocess(heads, (640, 640), .001, .7)[0]), 0)
        heads["0"][0, 20, 30, :4] = 0
        heads["0"][0, 20, 30, 4:6] = 9
        boxes, scores, ids = postprocess(dict(reversed(list(heads.items()))), (640, 320), .001, .7)
        np.testing.assert_allclose(boxes, [[119.5, 157.5, 124.5, 170.5]], atol=1e-4)
        self.assertEqual(ids.tolist(), [0])
        self.assertGreater(scores[0], .99)
        heads["1"][0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            postprocess(heads, (640, 640), .001, .7)

    def test_p6_stride64_and_backprojection(self):
        import numpy as np
        from samples.vision.yolov5.evaluator.v7_predictor import postprocess
        profiles = [PROFILES[size + "6-v7.0"] for size in "nsmlx"]
        self.assertEqual(len(set(profiles)), 5)
        heads = {str(n): np.full((1, n, n, 255), -40., np.float32) for n in (20, 40, 80, 160)}
        heads["20"][0, 10, 10, :6] = 0
        boxes, scores, ids = postprocess(heads, (320, 1280), .2, .7, p6=True)
        np.testing.assert_allclose(boxes, [[454, 91.125, 890, 244.875]])
        self.assertEqual(ids.tolist(), [0])
        self.assertEqual(scores.tolist(), [.25])
        with self.assertRaises(ValueError):
            postprocess(heads, (320, 1280), .2, .7)
        del heads["20"]
        with self.assertRaises(ValueError):
            postprocess(heads, (320, 1280), .2, .7, p6=True)

    def test_p6_s_calibration_rejects_p5(self):
        from json import dumps
        recipes = Path(__file__).resolve().parents[1] / "conversion/recipes"
        template, = recipes.glob("n_v7*.yaml")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = root / "input.onnx"
            graph.write_bytes(b"fixture")
            manifest = root / "calibration-manifest.json"
            args = SimpleNamespace(template=template, onnx=graph, calibration=root, working=root,
                                   output=root / "s.yaml", target="s100", variant="m6-v7.0")
            manifest.write_text(dumps({"images": [{"shape": [1, 3, 640, 640]}]}))
            with self.assertRaises(ValueError):
                configure(args)
            manifest.write_text(dumps({"images": [{"shape": [1, 3, 1280, 1280]}]}))
            configure(args)
            config = yaml.safe_load(args.output.read_text())
            self.assertEqual(config["input_parameters"]["input_shape"], "1x3x1280x1280")
