# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Common grayscale encoding for offline and board inference."""

import cv2
import numpy as np
from utils.py_utils.image import bgr_to_nv12_planes


def encode(image):
    """Encode per-image contrast as grayscale bytes for calibration and inference.

    Args:
        image: Nonempty uint8 BGR frame of shape (H, W, 3).

    Returns:
        A uint8 (480, 640, 3) image with equal BGR channels, centered at
        128 with 32 intensity levels per standard deviation before clipping.

    Raises:
        ValueError: The frame is empty or has the wrong dtype or layout.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or not image.size
        or image.dtype != np.uint8
    ):
        raise ValueError("Expected nonempty uint8 BGR")
    # Stretch both axes to the model size. No padding offsets enter the inverse map.
    resized = cv2.resize(image, (640, 480), interpolation=cv2.INTER_LINEAR_EXACT)
    # Use the channel mean expected by XFeat, with equal weight for B, G and R.
    gray = resized.mean(axis=2)
    mean, std = cv2.meanStdDev(gray)
    # Stabilize flat images with epsilon and add half a level before rounding down.
    pixels = np.floor(
        (gray - mean.item()) * (32 / np.sqrt(std.item() ** 2 + 1e-5)) + 128.5
    )
    return cv2.cvtColor(pixels.clip(0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def normalized(encoded):
    """Simulate the board's NV12 conversion and input scaling for the FP32 graph.

    Args:
        encoded: Replicated grayscale uint8 BGR (480, 640, 3) from encode.

    Returns:
        Contiguous float32 RGB (1, 3, 480, 640) in NCHW order.

    Raises:
        ValueError: The converted bytes cannot form a 640×480 NV12 frame.
        cv2.error: OpenCV cannot convert the supplied pixels.
    """
    y, uv = bgr_to_nv12_planes(encoded)
    # Place interleaved UV below Y to reproduce limited-range NV12 rounding.
    packed = np.concatenate([y.ravel(), uv.ravel()]).reshape(720, 640)
    rgb = cv2.cvtColor(packed, cv2.COLOR_YUV2RGB_NV12)
    # Apply the compiler's mean and scale after converting back to RGB.
    return np.ascontiguousarray(
        (rgb.transpose(2, 0, 1)[None].astype(np.float32) - 128) / 32
    )
