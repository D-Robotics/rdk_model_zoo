# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from samples.vision.yolov5.runtime.python.segmentation import YOLOv5Segmentation


class SegmentationConstruction(unittest.TestCase):
    @patch("utils.py_utils.runtime.RuntimeSession")
    def test_unknown_board_before_sdk_load(self, session_type):
        with self.assertRaisesRegex(ValueError, "Unknown concrete target"):
            YOLOv5Segmentation("artifact", target="unknown")
        session_type.assert_not_called()

    @patch("utils.py_utils.runtime.RuntimeSession")
    def test_invalid_board_model_count(self, session_type):
        session = session_type.return_value
        for names in ([], ["a", "b"]):
            session.runtime = SimpleNamespace(model_names=names)
            with self.assertRaisesRegex(ValueError, "standalone"):
                YOLOv5Segmentation("artifact", target="s600")
        session.run.assert_not_called()
