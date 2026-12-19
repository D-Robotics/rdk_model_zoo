# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import numpy as np

from samples.vision.clip.evaluator import text_parity as text


@patch.object(text, "COUNT", 2)
class TextParityTests(unittest.TestCase):
    def test_order_and_mismatch_count(self):
        tokens = np.zeros((2, 77), dtype=np.int32)
        tokens[1, 0] = 1
        vectors = np.eye(2, 512, dtype=np.float32)
        rows = text.encode(lambda x: vectors[x[:, 0]], tokens)
        result = text.compare(vectors, rows)
        self.assertEqual(result["mismatches"], 0)
        self.assertEqual(result["min_cosine"], 1)
        self.assertEqual(text.compare(vectors, rows[::-1])["mismatches"], 2)

    def test_invalid_inputs(self):
        x = np.zeros((2, 77), dtype=np.int32)
        for tokens in (x[:1], x[:, :76], x.astype(np.float32), x - 1, x + 49408):
            with self.assertRaises(ValueError):
                text.encode(lambda _: self.fail("invalid token array reached model"), tokens)
        vectors = np.eye(2, 512, dtype=np.float32)
        for rows in (vectors[:1], vectors[:, :1], vectors * 0, vectors * np.nan, vectors * 2):
            with self.assertRaises(ValueError):
                text.compare(vectors, rows)

    def test_tolerance_and_non_unit_output(self):
        ref = np.eye(2, 512, dtype=np.float32)
        changed = ref.copy()
        changed[:, 2] = [9e-5, 1.1e-4]
        self.assertEqual(text.compare(ref, changed)["mismatches"], 1)
        with self.assertRaises(ValueError):
            text.encode(lambda _: ref, np.zeros((2, 77), dtype=np.int32))
