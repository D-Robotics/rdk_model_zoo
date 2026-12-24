# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Common grayscale encoding for offline and board inference."""

import cv2
import numpy as np
from utils.py_utils.image import bgr_to_nv12_planes


def encode(image):
    """Encode instance-normalized uint8 BGR as replicated grayscale at 32 levels per sigma."""
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or not image.size
        or image.dtype != np.uint8
    ):
        raise ValueError("Expected nonempty uint8 BGR")
    resized = cv2.resize(image, (640, 480), interpolation=cv2.INTER_LINEAR_EXACT)
    gray = resized.mean(axis=2)
    mean, std = cv2.meanStdDev(gray)
    pixels = np.floor(
        (gray - mean.item()) * (32 / np.sqrt(std.item() ** 2 + 1e-5)) + 128.5
    )
    return cv2.cvtColor(pixels.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def normalized(encoded):
    """Simulate the limited-range NV12 round trip and compiler input transform."""
    y, uv = bgr_to_nv12_planes(encoded)
    packed = np.concatenate([y.ravel(), uv.ravel()]).reshape(720, 640)
    rgb = cv2.cvtColor(packed, cv2.COLOR_YUV2RGB_NV12)
    return np.ascontiguousarray(
        (rgb.transpose(2, 0, 1)[None].astype(np.float32) - 128) / 32
    )
