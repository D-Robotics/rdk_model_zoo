"""Lock the distinct calibration domains of Mapper and hb_compile."""

from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest
import cv2
import numpy as np
from samples.vision.hand_landmark.conversion import prepare as ptq


class Calibration(unittest.TestCase):
    def test_domain_and_precision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.full((16, 16, 3), [12, 32, 255], np.uint8)
            self.assertTrue(cv2.imwrite(str(root / "input.png"), pixels))
            manifest = {}
            for v in (11, 17):
                for stage in ("palm", "landmark"):
                    path = root / f"{stage}_{v}.onnx"
                    path.write_bytes(b"test fixture")
                    manifest[path.name] = {"sha256": ptq.sha256_file(path)}
            (root / "manifest.json").write_text(json.dumps(manifest))
            for target in ptq.MARCH:
                args = SimpleNamespace(
                    output_dir=root,
                    target=target,
                    scenes=root,
                    crops=root,
                    coord_int16=True,
                    palm_int16=False,
                    palm_calibration="kl",
                )
                ptq.prepare(args)
                for stage, size in (("palm", 192), ("landmark", 224)):
                    work = root / target
                    data = np.fromfile(work / f"cal_{stage}/0.rgb", np.float32).reshape(
                        3, size, size
                    )
                    np.testing.assert_allclose(
                        data[:, 50, 50],
                        np.array([255, 32, 12]) / (1 if target == "x5" else 255),
                    )
                    config = ptq.yaml.safe_load((work / f"{stage}.yaml").read_text())
                    self.assertEqual(
                        config["calibration_parameters"]["calibration_type"],
                        "kl" if stage == "palm" else "max",
                    )
                    self.assertEqual(
                        ptq.recipe(target, stage, size, False)[
                            "calibration_parameters"
                        ]["calibration_type"],
                        "max",
                    )
                    params = config["model_parameters"]
                    expected = (
                        {"landmarks_conv": {"ON": "BPU", "OutputType": "int16"}}
                        if stage == "landmark"
                        else {}
                    )
                    self.assertEqual(params.get("node_info", {}), expected)
                    self.assertNotIn(
                        "node_info",
                        ptq.recipe(target, stage, size, False)["model_parameters"],
                    )
            (root / "palm_17.onnx").write_bytes(b"modified")
            with self.assertRaises(ValueError):
                ptq.prepare(args)

    def test_feature_precision(self):
        import onnx
        from onnx.helper import make_node

        for stage, layout, count in [
            ("palm", "Transpose", 4),
            ("landmark", "Flatten", 3),
        ]:
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as tmp:
                model = onnx.ModelProto()
                nodes = model.graph.node
                nodes.append(make_node("Conv", ["image"], ["feature"], name="feature"))
                for i in range(count):
                    name = f"projection_{i}"
                    nodes.append(make_node("Conv", ["feature"], [name], name=name))
                    nodes.append(
                        make_node(layout, [name], [name + "_out"], name=name + "_out")
                    )
                path = Path(tmp) / f"{stage}.onnx"
                onnx.save(model, path)
                self.assertEqual(
                    ptq.feature_precision(path, stage),
                    {"feature": {"ON": "BPU", "OutputType": "int16"}},
                )
                nodes.pop()
                onnx.save(model, path)
                with self.assertRaisesRegex(ValueError, "projections"):
                    ptq.feature_precision(path, stage)

    def test_x5_prelu_factorization_and_sign_guard(self):
        import onnx
        from samples.vision.hand_landmark.conversion.x5_palm import (
            split_slopes,
            check_signs,
        )

        alpha = np.array([-4.5, -1.0, 0.0, 3.5], np.float32)
        factor, reduced = split_slopes(alpha)
        x = np.arange(-8, 9, dtype=np.float32)[:, None]
        y = np.where(x >= 0, x, x * factor)
        np.testing.assert_array_equal(
            np.where(y >= 0, y, y * reduced), np.where(x >= 0, x, x * alpha)
        )
        self.assertLessEqual(abs(reduced.min()), reduced.max())
        with self.assertRaisesRegex(ValueError, "range"):
            split_slopes(np.array([-5.0, 1.0], np.float32))

        def graph(op, slopes):
            m = onnx.ModelProto()
            m.graph.initializer.append(onnx.numpy_helper.from_array(slopes, "a"))
            m.graph.node.append(
                onnx.helper.make_node(op, ["x", "a"], ["y"], name="test")
            )
            return m

        ref = graph("PRelu", alpha)
        q = np.array([-125, -30, 0, 90], np.int16)
        self.assertEqual(check_signs(ref, graph("HzSPRelu", q)), 1)
        q[0] = 125
        with self.assertRaisesRegex(ValueError, "Reversed"):
            check_signs(ref, graph("HzSPRelu", q))
        with self.assertRaisesRegex(ValueError, "Missing"):
            check_signs(ref, ref)

    def test_x5_dense_downsample(self):
        import onnx
        from samples.vision.hand_landmark.conversion.x5_palm import expand_downsample

        a = np.arange(50, dtype=np.float32).reshape(2, 1, 5, 5)
        w = onnx.numpy_helper.from_array(a, "kernel")
        n = onnx.helper.make_node("Conv", ["image", "kernel"], ["y"], group=2)
        expand_downsample(n, w)
        dense = onnx.numpy_helper.to_array(w)
        self.assertEqual(n.attribute[0].i, 1)
        np.testing.assert_array_equal(dense[[0, 1], [0, 1]], a[:, 0])
        np.testing.assert_array_equal(dense[[0, 1], [1, 0]], 0)
