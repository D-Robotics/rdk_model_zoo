# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

import numpy as np

from samples.vision.yoloe.conversion.export_prompt26 import export, visual_prompt


class PromptTest(unittest.TestCase):
    @patch("samples.vision.yoloe.conversion.export_prompt26._export")
    def test_native_backend_restored_after_failed_export(self, run):
        def check(args):
            self.assertFalse(torch.backends.mkldnn.enabled)
            raise ValueError("mismatch")

        run.side_effect = check
        initial = torch.backends.mkldnn.enabled
        with self.assertRaisesRegex(ValueError, "mismatch"):
            export(Mock(native_cpu=True))
        self.assertEqual(torch.backends.mkldnn.enabled, initial)

    def test_binary_prompt_order_and_scaling(self):
        rgb = np.zeros((640, 640, 3), np.uint8)
        rgb[:, :, 2] = 255
        masks = np.zeros((2, 640, 640), np.uint8)
        masks[0, :, :320] = 1
        masks[1, :, 320:] = 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prompt.npz"
            model = Mock()
            np.savez(path, rgb=rgb, masks=masks)
            visual_prompt(model, path, 2)
            image, down = model.get_visual_pe.call_args.args
            self.assertEqual(tuple(image.shape), (1, 3, 640, 640))
            self.assertEqual(image[0, :, 0, 0].tolist(), [0., 0., 1.])
            self.assertEqual(tuple(down.shape), (1, 2, 80, 80))
            self.assertEqual(down[0, :, 0, 0].tolist(), [1., 0.])
            with self.assertRaises(ValueError):
                visual_prompt(model, path, 1)
            for value in (0, 2):
                masks[1] = value
                np.savez(path, rgb=rgb, masks=masks)
                with self.assertRaises(ValueError):
                    visual_prompt(model, path, 2)
