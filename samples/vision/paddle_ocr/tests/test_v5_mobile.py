# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest

from samples.vision.paddle_ocr.conversion.freeze_v5_mobile import alphabet, SOURCES


class V5MobileTest(unittest.TestCase):
    def test_pinned_sources(self):
        self.assertEqual(len(SOURCES), 11)
        self.assertEqual(len(set(SOURCES.values())), 11)
        for sha in SOURCES.values():
            self.assertRegex(sha, r"^[0-9a-f]{64}$")

    def test_order_and_duplicate_tokens(self):
        self.assertEqual(alphabet("a\nب\na", 5), ["blank", "a", "ب", "a", " "])
        for value in ("a\n", "a\n\nb", "a"):
            with self.assertRaises(ValueError):
                alphabet(value, 4)
