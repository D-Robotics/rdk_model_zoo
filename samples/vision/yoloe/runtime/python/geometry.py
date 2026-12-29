# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""YOLOE-11/v8 geometry shared by calibration, ONNX evaluation and board inference."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ImageTransform:
    """Record the actual resize for one frame.

    Attributes:
        original_size: Source height and width in pixels.
        model_size: Canvas height and width in pixels.
        resized_size: Content height and width before padding.
        padding: Left, top, right and bottom margins in pixels.
        scale_x: Actual ratio of resized to original width.
        scale_y: Actual ratio of resized to original height.
        resize_type: Zero for stretch or one for letterbox.
    """

    original_size: tuple[int, int]
    model_size: tuple[int, int]
    resized_size: tuple[int, int]
    padding: tuple[int, int, int, int]
    scale_x: float
    scale_y: float
    resize_type: int = 1

    def __post_init__(self):
        left, top, right, bottom = self.padding
        height, width = self.resized_size
        if (min(*self.original_size, height, width) <= 0 or min(self.padding) < 0
                or self.model_size != (height + top + bottom, width + left + right)
                or self.resize_type not in (0, 1)):
            raise ValueError("Invalid YOLOE resize or padding geometry.")
        if not np.isfinite([self.scale_x, self.scale_y]).all() or min(self.scale_x, self.scale_y) <= 0:
            raise ValueError("Resize scales must be finite and positive.")


def resize_with_transform(image, model_size, resize_type=1):
    """Return a BGR canvas and the transform used to place the image on it."""
    height, width = image.shape[:2]
    target_h, target_w = model_size
    if min(height, width, target_h, target_w) <= 0 or resize_type not in (0, 1):
        raise ValueError("Expected positive dimensions and resize_type 0 or 1.")
    if resize_type == 1:
        # DFL calibration truncates both axes independently, unlike PF26 rounding.
        ratio = min(target_h / height, target_w / width)
        resized_h = max(1, min(target_h, int(height * ratio)))
        resized_w = max(1, min(target_w, int(width * ratio)))
        interpolation = cv2.INTER_LINEAR
    else:
        resized_h, resized_w = target_h, target_w
        interpolation = cv2.INTER_NEAREST
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=interpolation)
    # Keep any odd padding pixel on the right or bottom for mask cropping.
    dx, dy = target_w - resized_w, target_h - resized_h
    left, top = dx // 2, dy // 2
    padding = (left, top, dx - left, dy - top)
    if dx or dy:
        resized = cv2.copyMakeBorder(resized, top, dy - top, left, dx - left,
                                     cv2.BORDER_CONSTANT, value=(127, 127, 127))
    transform = ImageTransform(
        (height, width), tuple(model_size), (resized_h, resized_w), padding,
        resized_w / width, resized_h / height, resize_type,
    )
    return resized, transform


def inverse_boxes(boxes, transform):
    """Restore float32 (N, 4) xyxy boxes and clip to the source image."""
    restored = np.array(boxes, dtype=np.float32, copy=True)
    if restored.ndim != 2 or restored.shape[1] != 4:
        raise ValueError("Expected boxes with shape (N, 4).")
    height, width = transform.original_size
    left, top, _, _ = transform.padding
    # Separate scales compensate for the fractional pixel lost by truncation.
    restored[:, 0::2] = np.clip((restored[:, 0::2] - left) / transform.scale_x, 0, width)
    restored[:, 1::2] = np.clip((restored[:, 1::2] - top) / transform.scale_y, 0, height)
    return restored
