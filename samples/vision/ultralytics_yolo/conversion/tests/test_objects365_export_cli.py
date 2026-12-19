# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""The Objects365 exporter help is available without a PyTorch dependency."""
import contextlib
import io
import sys
import unittest
from unittest.mock import patch

from samples.vision.ultralytics_yolo.conversion.yolo26 import objects365_export


class Objects365ExportCLI(unittest.TestCase):
    def test_help_does_not_import_torch(self):
        with patch.dict(sys.modules, {"torch": None}), \
                patch.object(sys, "argv", ["export", "--help"]), \
                contextlib.redirect_stdout(io.StringIO()) as stdout, \
                self.assertRaises(SystemExit) as error:
            objects365_export.main("seg", {}, None)
        self.assertEqual(error.exception.code, 0)
        self.assertIn("--opset", stdout.getvalue())
