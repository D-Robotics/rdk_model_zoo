# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""BGR feature maps shared by PP-OCRv3 export, calibration and S inference."""

import math

import cv2
import numpy as np


def prepare(bgr: np.ndarray, role: str) -> np.ndarray:
    """Resize and normalize one BGR image for a PP-OCRv3 feature-map model.

    Args:
        bgr: Nonempty uint8 image or word crop with shape (H, W, 3).
        role: "det" for the detector or "rec" for the recognizer.

    Returns:
        Contiguous float32 NCHW tensor, (1, 3, 640, 640) for detection
        or (1, 3, 48, 320) for recognition.

    Raises:
        ValueError: Invalid input image or stage name.
    """
    if (not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3
            or not bgr.size or bgr.dtype != np.uint8):
        raise ValueError("Expected a nonempty uint8 BGR image.")
    if role == "det":
        # The graph expects the training normalization in BGR channel order.
        resized = cv2.resize(bgr, (640, 640), interpolation=cv2.INTER_LINEAR)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        normalized = (resized.astype(np.float32) / 255 - mean) / std
        return np.ascontiguousarray(normalized.transpose(2, 0, 1)[None])
    if role != "rec":
        raise ValueError(f"Unknown PP-OCRv3 role {role!r}.")

    # Round up to retain the last column, then pad in normalized space.
    width = min(320, math.ceil(48 * bgr.shape[1] / bgr.shape[0]))
    resized = cv2.resize(bgr, (width, 48), interpolation=cv2.INTER_LINEAR)
    normalized = (resized.astype(np.float32) / 255 - 0.5) / 0.5
    result = np.zeros((1, 3, 48, 320), dtype=np.float32)
    result[0, :, :, :width] = normalized.transpose(2, 0, 1)
    return result
