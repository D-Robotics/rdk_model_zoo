"""Check S11 prototype crops and binary ROI restoration against C++ semantics."""

import cv2
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from samples.vision.yoloe.runtime.python import yoloe as yoloe_runtime
from samples.vision.ultralytics_yolo.runtime.python.detect import ImageTransform


def _padding_transform():
    """A tall-image letterbox: horizontal padding 160 px on each side."""
    return ImageTransform(
        original_size=(1280, 640),
        model_size=(640, 640),
        resized_size=(640, 320),
        padding=(160, 0, 160, 0),
        scale_x=0.5,
        scale_y=0.5,
    )


def _outputs_with_one_anchor(classes=3, stride=32):
    """Ten semantic heads with exactly one confidently selected anchor.

    The classification logit is high only for class 0 at anchor (0, 0); box
    distributions are uniform zeros, which decodes through the DFL expectation
    to a box extending past the letterbox padding into negative coordinates.
    """
    heads = {}
    selected = f"cls_{stride}"
    for stride in (8, 16, 32):
        grid = 640 // stride
        cls = np.full((1, grid, grid, classes), -10.0, np.float32)
        box = np.zeros((1, grid, grid, 4 * 16), np.float32)
        mces = np.zeros((1, grid, grid, 32), np.float32)
        heads[f"cls_{stride}"] = cls
        heads[f"box_{stride}"] = box
        heads[f"mces_{stride}"] = mces
    heads[selected][0, 0, 0, 0] = 5.0
    heads["protos"] = np.ones((1, 160, 160, 32), np.float32)
    return heads


class MaskCropParityTests(unittest.TestCase):
    def _decode(self, box, morph=False):
        contract = SimpleNamespace(strides=(8, 16, 32), reg_bins=16)
        heads = _outputs_with_one_anchor()
        heads["mces_32"][0, 0, 0, 0] = 1
        proto = np.random.default_rng(42).integers(0, 2, (160, 160), dtype=np.uint8)
        heads["protos"][0, :, :, 0] = proto
        with mock.patch.object(
            yoloe_runtime.post, "decode_boxes",
            side_effect=[np.empty((0, 4), np.float32)] * 2 + [np.array([box], np.float32)],
        ):
            result = yoloe_runtime.decode_s11(
                heads, contract, _padding_transform(), .25, .7, do_morph=morph
            )
        return proto, result[3][0]

    def test_content_crop_and_binary_lanczos(self):
        for box, crop, size in [
            ([-224, -224, 256, 256], np.s_[:64, 40:64], (192, 512)),
            ([152, 512, 520, 680], np.s_[128:160, 40:120], (640, 256)),
        ]:
            for morph in (False, True):
                proto, mask = self._decode(box, morph)
                expected = cv2.resize(proto[crop], size, interpolation=cv2.INTER_LANCZOS4)
                if morph:
                    expected = cv2.morphologyEx(expected, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
                self.assertEqual(mask.dtype, np.uint8)
                np.testing.assert_array_equal(mask, expected > 0)

    def test_degenerate_original_and_prototype_axes(self):
        for box, shape in [
            ([160, 0, 160.25, 10], (20, 0)),
            ([160, 0, 170, .25], (0, 20)),
            ([160, 0, 161, 10], (20, 2)),
        ]:
            _, mask = self._decode(box)
            self.assertEqual(mask.shape, shape)
            self.assertFalse(mask.any())

    def test_padding_only_anchor_is_removed(self):
        contract = SimpleNamespace(strides=(8, 16, 32), classes=3, mces_num=32, reg_bins=16)
        values = yoloe_runtime.decode_s11(
            _outputs_with_one_anchor(stride=8), contract, _padding_transform(), .25, .7, do_morph=False
        )
        self.assertEqual([len(field) for field in values], [0, 0, 0, 0])

if __name__ == "__main__":
    unittest.main()
