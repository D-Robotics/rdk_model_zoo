# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for dense instance masks on memory-limited boards."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from samples.vision.ultralytics_yolo.runtime.python import segment


class DenseMasks(unittest.TestCase):
    def test_mask_batches_preserve_order_and_tail(self):
        transform = SimpleNamespace(model_size=(8, 8), original_size=(8, 8),
                                    padding=(0, 0, 0, 0))
        prototype = np.ones((8, 8, 2), dtype=np.float32)
        prototype[:, :, 1] = np.arange(8)
        count = 129
        coefficients = np.ones((count, 2), dtype=np.float32)
        coefficients[:, 0] = -(np.arange(count) % 8)
        boxes = np.tile(np.array([0, 0, 8, 8], np.float32), (count, 1))
        with patch.object(segment, "sigmoid", wraps=segment.sigmoid) as sigmoid:
            masks = segment._probability_roi_masks(
                prototype, coefficients, boxes, boxes, transform
            )
        self.assertEqual(len(masks), count)
        self.assertLessEqual(max(c.args[0].shape[0] for c in sigmoid.call_args_list), 64)
        expected = (coefficients @ prototype.reshape(-1, 2).T > 0).reshape(count, 8, 8)
        np.testing.assert_array_equal(np.stack(masks), expected)
        self.assertTrue(all(m.flags.owndata for m in masks))
