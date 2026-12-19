# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from samples.vision.ultralytics_yolo.conversion.yolo26.objects365_export import layout, verify
from samples.vision.ultralytics_yolo.conversion.yolo26.export_objects365_seg import WEIGHTS

TASK = 'seg'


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
        self.assertEqual(set(WEIGHTS), {f'yolo26{s}-objv1-seg.pt' for s in 'nsmlx'})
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

    def test_keep_global_pairs_and_last_category(self):
        from samples.vision.ultralytics_yolo.runtime.python.objects365 import select_objects365
        out = {}
        for stride in (8, 16, 32):
            grid = 640 // stride
            out[f'cls_{stride}'] = np.full((1, grid, grid, 365), -50, np.float32)
            out[f'box_{stride}'] = np.ones((1, grid, grid, 4), np.float32)
            out[f'mces_{stride}'] = np.ones((1, grid, grid, 32), np.float32)
        out['cls_32'][0, 5, 5, 364] = 4
        out['cls_32'][0, 5, 5, 0] = 3
        out['protos'] = np.ones((1, 160, 160, 32), np.float32)
        from types import SimpleNamespace
        runner = SimpleNamespace(input_size=(640, 640))

        from samples.vision.ultralytics_yolo.runtime.python.segment import YOLO26Seg, YOLO26SegConfig
        cfg = YOLO26SegConfig("unused", classes_num=365, objects365=True)
        model = YOLO26Seg(cfg, runner=runner)
        boxes, scores, labels, masks = model.postprocess(out, 640, 640)
        stretch = YOLO26SegConfig("unused", classes_num=365, objects365=True, resize_type=0)
        with self.assertRaisesRegex(ValueError, "letterbox"):
            YOLO26Seg(stretch, runner=runner).postprocess(out, 640, 640)
        self.assertEqual(len(masks), 2)
        np.testing.assert_array_equal(masks[0], masks[1])
        self.assertTrue(masks[0].any())

        self.assertEqual(labels.tolist(), [364, 0])
        np.testing.assert_array_equal(boxes, [[144, 144, 208, 208]] * 2)
        self.assertGreater(scores[0], scores[1])
        out['cls_8'][0, 1, 1, :] = 1
        _, scores, labels, _ = select_objects365(out, .25)
        self.assertEqual(len(scores), 300)
        self.assertEqual(labels[:4].tolist(), [364, 0, 0, 1])
        out['cls_8'][0, 1, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            select_objects365(out, .25)
