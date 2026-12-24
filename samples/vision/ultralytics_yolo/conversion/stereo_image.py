# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Mirror BaseDataset.load_image followed by StereoLetterBox at validation."""
import math

import cv2
import numpy as np


def stereo_canvas(left, right, *, siamese=False):
    """Return a single HWC left-RGB/right-RGB pair with shared interpolation."""
    if left is None or right is None or left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3:
        raise ValueError("Unreadable or mismatched stereo images")
    pair = np.concatenate([left[:, :, ::-1], right[:, :, ::-1]], axis=2)
    height, width = pair.shape[:2]
    ratio = 1248 / max(height, width)
    if ratio != 1:
        width, height = [min(math.ceil(dim * ratio), 1248) for dim in (width, height)]
        if siamese:
            # Legacy Stereo3DDetDataset resizes BGR views before concatenation.
            pair = np.concatenate([cv2.resize(view, (width, height))[:, :, ::-1]
                                   for view in (left, right)], axis=2)
        else:
            pair = cv2.resize(pair, (width, height), interpolation=cv2.INTER_LINEAR)
    scale = min(384 / height, 1248 / width, 1.0)
    h, w = round(height * scale), round(width * scale)
    if (h, w) != (height, width):
        pair = cv2.resize(pair, (w, h), interpolation=cv2.INTER_LINEAR)
    y, x = (384 - h) // 2, (1248 - w) // 2
    canvas = np.full((384, 1248, 6), 114, np.uint8)
    canvas[y:y+h, x:x+w] = pair
    return canvas
