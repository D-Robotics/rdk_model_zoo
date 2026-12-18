# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from samples.vision.ultralytics_yolo.runtime.python.rtdetr import decode


class QueryDecodeTest(unittest.TestCase):
    def test_multiple_classes_same_query_and_stretch(self):
        queries = np.zeros((1, 300, 84), np.float32)
        queries[0, 2, :4] = [.5, .5, .25, .5]
        queries[0, 2, [4, 83]] = [.6, .9]
        queries[0, 3, 5] = .2
        boxes, scores, labels = decode(queries, (400, 800, 3), .25)
        np.testing.assert_array_equal(labels, [79, 0])
        np.testing.assert_allclose(scores, [.9, .6])
        np.testing.assert_array_equal(boxes, [[300, 100, 500, 300]] * 2)

    def test_topk_and_bad_output(self):
        queries = np.ones((1, 300, 84), np.float32)
        self.assertEqual(len(decode(queries, (10, 10), .25)[0]), 300)
        queries[0, 1, 5] = np.nan
        with self.assertRaises(ValueError):
            decode(queries, (10, 10), .25)
