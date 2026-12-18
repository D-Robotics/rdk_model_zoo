# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Single-box prompt protocol for SAM, SAM 2 and SAM 2.1 image models."""
import cv2
import numpy as np

SIDE = 1024
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def prepare(image):
    """Resize the long side to 1024. Keep the original top left as the origin."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Expected a non-empty BGR uint8 image")
    h, w = image.shape[:2]
    scale = SIDE / max(h, w)
    width, height = round(w * scale), round(h * scale)
    if min(width, height) < 1:
        raise ValueError("Image aspect ratio is too extreme for this encoder")
    canvas = np.full((SIDE, SIDE, 3), 114, np.uint8)
    canvas[:height, :width] = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return canvas


def normalized(canvas):
    rgb = (canvas[:, :, ::-1].astype(np.float32) - MEAN) / STD
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def prompt(box, shape):
    h, w = shape[:2]
    values = np.asarray(box, np.float32)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("Expected one finite XYXY box")
    x1, y1, x2, y2 = values
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError("Box must have positive area and lie inside the source image")
    return values[None] * np.float32(SIDE / max(w, h))


def select(masks, scores, sam2):
    """SAM 2 falls back to the highest-scoring alternate when token zero is unstable."""
    if masks.shape != (1, 4, 256, 256) or scores.shape != (1, 4):
        raise ValueError("Expected four mask logits and four quality scores")
    if not np.isfinite(masks).all() or not np.isfinite(scores).all():
        raise ValueError("Non-finite decoder output")
    index = 0
    if sam2:
        area = np.count_nonzero(masks[0, 0] > -0.05)
        if area and np.count_nonzero(masks[0, 0] > 0.05) / area < 0.98:
            index = 1 + int(np.argmax(scores[0, 1:]))
    return masks[0, index], float(scores[0, index]), index


def restore(logits, shape):
    h, w = shape[:2]
    scale = 256 / max(h, w)
    cropped = logits[:round(h * scale), :round(w * scale)]
    if not cropped.size:
        raise ValueError("Image aspect ratio is too extreme for mask restoration")
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR) > 0
