# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Reject malformed metadata before the first execution."""

from unittest import TestCase, mock
import numpy as np
from samples.vision.yolo26_semseg.tests.test_semseg import Fake, semseg


class Construction(TestCase):
    def test_descriptor_rejection(self):
        for key, value in [
            ("model_names", ["a", "b"]),
            ("input_shapes", {"images": (1, 3, 512, 512)}),
            ("input_dtypes", {"images": np.float32}),
            ("output_shapes", {"o": (1, 80, 80, 80)}),
            ("output_names", []),
            ("output_dtypes", {"o": np.uint16}),
            ("output_dtypes", {"o": np.int8}),
        ]:
            session = Fake("", "x5")
            setattr(session.runtime, key, value)
            with (
                mock.patch.object(semseg, "RuntimeSession", return_value=session),
                self.assertRaises((ValueError, RuntimeError)),
            ):
                semseg.YOLO26SemSeg("fake", "x5")
            self.assertTrue(session.closed)

    def test_target(self):
        with self.assertRaises(ValueError):
            semseg.YOLO26SemSeg("fake", "other")

    def test_invalid_scale(self):
        from types import SimpleNamespace

        for scales, axis in [
            ([0], 1),
            ([float("nan")], 1),
            ([1] * 150, 3),
            ([1] * 80, 2),
        ]:
            session = Fake("", "s600")
            session.runtime.output_dtypes = {"o": np.int8}
            session.runtime.output_quants = {
                "o": SimpleNamespace(
                    quant_type="SCALE", zero_point=[], scale=scales, axis=axis
                )
            }
            with (
                mock.patch.object(semseg, "RuntimeSession", return_value=session),
                self.assertRaises(ValueError),
            ):
                semseg.YOLO26SemSeg("fake", "s600")
            self.assertTrue(session.closed)

    def test_uint8_logits_require_ucp_and_scale(self):
        from types import SimpleNamespace

        for target in ("x5", "s100", "s100p", "s600"):
            session = Fake("", target)
            session.runtime.output_dtypes = {"o": "U8"}
            session.runtime.output_quants = {
                "o": SimpleNamespace(quant_type="SCALE", axis=1, scale=[1], zero_point=[])
            }
            with mock.patch.object(semseg, "RuntimeSession", return_value=session):
                if target == "x5":
                    with self.assertRaises(ValueError):
                        semseg.YOLO26SemSeg("fake", target)
                else:
                    semseg.YOLO26SemSeg("fake", target).close()
                    session.runtime.output_quants.clear()
                    with self.assertRaises(ValueError):
                        semseg.YOLO26SemSeg("fake", target)
            self.assertTrue(session.closed)
