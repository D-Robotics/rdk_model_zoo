# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Check call order and frame-local stage arguments."""

from unittest import TestCase
from samples.vision.yolo26_semseg.runtime.python.semseg import YOLO26SemSeg


class Stages(TestCase):
    def test_dataflow(self):
        m = object.__new__(YOLO26SemSeg)
        m.preprocess = lambda image: (image + 1, "roi")
        m.infer = lambda inputs: inputs * 2
        m.postprocess = lambda *args: args
        self.assertEqual(m.predict(3), (8, 3, "roi"))
