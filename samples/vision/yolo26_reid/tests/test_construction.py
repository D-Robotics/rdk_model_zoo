"""Reject malformed descriptors before the first execution."""

from types import SimpleNamespace
from unittest import TestCase, mock
import numpy as np
from samples.vision.yolo26_reid.runtime.python import reid
from samples.vision.yolo26_reid.tests.test_reid import Fake


class Construction(TestCase):
    def test_input_descriptors(self):
        cases = [
            ("x5", "input_names", ["bad"]),
            ("x5", "input_shapes", {"images": (1, 3, 640, 640)}),
            ("x5", "input_dtypes", {"images": np.float32}),
            ("x5", "input_names", ["images", "extra"]),
            ("s100", "input_names", ["y", "bad"]),
            ("s100", "input_shapes", {"y": (1, 448, 448, 1), "uv": (1, 224, 224, 1)}),
            ("s100", "input_dtypes", {"y": np.float32, "uv": np.uint8}),
        ]
        for target, key, value in cases:
            fake = Fake("", target)
            setattr(fake.runtime, key, value)
            with (
                mock.patch.object(reid, "RuntimeSession", return_value=fake),
                self.assertRaises(ValueError),
            ):
                reid.Yolo26ReID("fake", target)
            self.assertTrue(fake.closed)

    def test_output_descriptors(self):
        cases = [
            ("x5", "model_names", ["a", "b"]),
            ("x5", "output_names", []),
            ("x5", "output_names", [" "]),
            ("x5", "output_shapes", {"o": (1, 511)}),
            ("x5", "output_dtypes", {"o": np.uint8}),
            ("s100", "output_shapes", {"o": (512, 1)}),
            ("s100", "output_dtypes", {"o": np.int64}),
        ]
        for target, key, value in cases:
            fake = Fake("", target)
            setattr(fake.runtime, key, value)
            with (
                mock.patch.object(reid, "RuntimeSession", return_value=fake),
                self.assertRaises(ValueError),
            ):
                reid.Yolo26ReID("fake", target)
            self.assertTrue(fake.closed)

    def test_quantization_metadata(self):
        for target in ("s100", "s100p", "s600"):
            for quant in [
                None,
                SimpleNamespace(quant_type="SCALE", scale=[1], axis=1),
                SimpleNamespace(
                    quant_type="SCALE", scale=[1, 2, 3], zero_point=[0], axis=1
                ),
                SimpleNamespace(
                    quant_type="SCALE", scale=[0] * 512, zero_point=[0], axis=1
                ),
                SimpleNamespace(
                    quant_type="VECTOR", scale=[1], zero_point=[0], axis=1
                ),
            ]:
                fake = Fake("", target)
                fake.runtime.output_dtypes = {"o": np.int8}
                if quant is not None:
                    fake.runtime.output_quants = {"o": quant}
                with (
                    mock.patch.object(reid, "RuntimeSession", return_value=fake),
                    self.assertRaises(ValueError),
                ):
                    reid.Yolo26ReID("fake", target)
                self.assertTrue(fake.closed)

    def test_resize_and_target(self):
        with mock.patch.object(reid, "RuntimeSession") as session:
            for target, resize in [("unknown", 0), ("x5", 1), ("s100", 99)]:
                with self.assertRaises(ValueError):
                    reid.Yolo26ReID("fake", target, resize)
            session.assert_not_called()
