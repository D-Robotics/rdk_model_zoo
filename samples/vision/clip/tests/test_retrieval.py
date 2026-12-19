# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
import unittest

import numpy as np

from samples.vision.clip.evaluator.retrieval import features, recalls


class RetrievalTests(unittest.TestCase):
    def test_multiple_captions_and_stable_ties(self):
        gallery = np.eye(2, dtype=np.float32)
        text = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
        images = np.array([3, 5])
        owners = np.array([3, 5, 5])
        forward = recalls(gallery, text, images, owners)
        reverse = recalls(text, gallery, owners, images)
        self.assertEqual(forward["recall_1"], 1)
        self.assertAlmostEqual(reverse["recall_1"], 2 / 3)
        self.assertEqual(reverse["recall_5"], 1)
        self.assertEqual(reverse["recall_10"], 1)

    def test_normalization_and_incomplete_inputs(self):
        row = np.ones((1, 512), np.float32)
        result = features(lambda x: x, [row], 1)
        self.assertAlmostEqual(float(np.linalg.norm(result)), 1, places=5)
        for bad in (np.zeros_like(row), row * np.nan, row[:, :1]):
            with self.assertRaises(ValueError):
                features(lambda x: x, [bad], 1)
        with self.assertRaises(ValueError):
            features(lambda x: x, [row], 2)

    def test_blt_crop_and_rgb_scale(self):
        import cv2
        from samples.vision.clip.runtime.python.retrieval_images import image_tensor
        frame = np.arange(112 * 200 * 3, dtype=np.uint8).reshape(112, 200, 3)
        resized = cv2.resize(frame, (400, 224), interpolation=cv2.INTER_LINEAR)
        rgb = resized[:, 88:312, ::-1].astype(np.float32) / 255
        x = image_tensor(frame, "mobileclip_blt")
        np.testing.assert_array_equal(x, rgb.transpose(2, 0, 1)[None])

    def test_mobileclip2_b_image_input(self):
        import cv2
        from samples.vision.clip.runtime.python.retrieval_images import PROFILES, image_tensor

        self.assertEqual(PROFILES["mobileclip2_b"], (224, 512))
        image = np.random.default_rng(7).integers(0, 256, (112, 200, 3), dtype=np.uint8)
        expected = cv2.resize(image, (400, 224), interpolation=cv2.INTER_LINEAR)
        rgb = expected[:, 88:312, ::-1].astype(np.float32) / 255
        result = image_tensor(image, "mobileclip2_b")
        self.assertTrue(result.flags.c_contiguous)
        np.testing.assert_array_equal(result, rgb.transpose(2, 0, 1)[None])

    def test_mobileclip2_b_checkpoint_requires_matching_text(self):
        from samples.vision.clip.conversion.export_mobileclip import image_source
        from pathlib import Path
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "mobileclip2_b.pt"
            weights.write_bytes(b"invalid")
            with self.assertRaisesRegex(ValueError, "mobileclip2_b.ts"):
                image_source("mobileclip_blt.ts", False, weights)
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                image_source("mobileclip2_b.ts", False, weights)
            with self.assertRaises(ValueError):
                image_source("mobileclip2_b.ts", True, weights)
            self.assertFalse(image_source("mobileclip2_b.ts", False, None))
            self.assertTrue(image_source("mobileclip_blt.ts", True, None))

    def test_mobile_profiles(self):
        from samples.vision.clip.conversion.export_mobileclip import specification
        from samples.vision.clip.runtime.python.retrieval_images import image_tensor
        for name, side in (("mobileclip2_s4", 256), ("mobileclip2_l14", 224)):
            for role in ("image", "text"):
                self.assertEqual(specification(f"{name}_{role}.ts"), (name, role, 768))
            frame = np.full((125, 300, 3), [255, 0, 128], np.uint8)
            x = image_tensor(frame, name)
            self.assertEqual(x.shape, (1, 3, side, side))
            self.assertEqual(x.dtype, np.float32)
            self.assertAlmostEqual(float(x[0, 0, 0, 0]), (128 / 255 - 0.48145466) / 0.26862954, places=6)
        for name in ("mobileclip2_b.ts", "mobileclip_blt.ts"):
            self.assertEqual(specification(name)[1:], ("text", 512))
        with self.assertRaises(ValueError):
            features(lambda x: x, [np.ones((1, 512))], 1, 768)
