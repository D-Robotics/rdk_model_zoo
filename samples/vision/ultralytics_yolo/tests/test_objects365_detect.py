# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from samples.vision.ultralytics_yolo.conversion.yolo26.objects365_export import layout, verify
from samples.vision.ultralytics_yolo.conversion.yolo26.export_objects365_detect import WEIGHTS

TASK = 'detect'


class Objects365Contract(unittest.TestCase):
    def setUp(self):
        self.outputs = {k: np.full(shape, i, np.float32)
                        for i, (k, shape) in enumerate(layout(TASK).items())}
        self.ref = {}
        for field in ('scores', 'boxes', 'mask_coefficient'):
            if field + '_8' in self.outputs:
                parts = [self.outputs[f'{field}_{stride}'] for stride in (8, 16, 32)]
                self.ref[field] = np.concatenate(
                    [a.reshape(1, -1, a.shape[-1]) for a in parts], axis=1).transpose(0, 2, 1)
        if TASK == 'seg':
            self.ref['proto'] = self.outputs['proto'].transpose(0, 3, 1, 2).copy()

    def test_all_scales_and_checkpoint_pins(self):
        self.assertEqual(set(WEIGHTS), {f'yolo26{s}-objv1-150.pt' for s in 'nsmlx'})
        self.assertEqual(len(set(WEIGHTS.values())), 5)
        self.assertEqual(self.ref['scores'].shape, (1, 365, 8400))
        self.assertEqual(len(self.outputs), 10 if TASK == 'seg' else 6)
        self.assertEqual(set(verify(TASK, self.outputs, self.ref).values()), {0.0})

    def test_incorrect_last_channel(self):
        self.outputs['scores_32'][0, -1, -1, 364] += 1
        with self.assertRaises(AssertionError):
            verify(TASK, self.outputs, self.ref)

    def test_wrong_layout(self):
        key = 'proto' if TASK == 'seg' else 'boxes_8'
        self.outputs[key] = self.outputs[key].transpose(0, 3, 1, 2)
        with self.assertRaises(ValueError):
            verify(TASK, self.outputs, self.ref)

    def test_probability_difference_near_zero_logit(self):
        self.outputs['scores_8'][0, 0, 0, 0] = .0009
        with self.assertRaisesRegex(AssertionError, 'probabilities'):
            verify(TASK, self.outputs, self.ref)

    def test_nonfinite(self):
        self.outputs['boxes_16'][0, 0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            verify(TASK, self.outputs, self.ref)
