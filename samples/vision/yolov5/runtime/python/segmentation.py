# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""YOLOv5 v7 instance segmentation with three packed anchor levels."""
from collections.abc import Mapping
from numbers import Integral, Real

import cv2
import numpy as np

from samples.vision.yolov5.runtime.python.detection import ANCHORS, STRIDES, classwise_nms


def letterbox(frame):
    """Resize a BGR frame without changing its aspect ratio.

    Args:
        frame: Nonempty uint8 image in HWC order.

    Returns:
        A padded 640-square image and (left, top, width, height, source_w, source_h).
    """
    if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
            or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
        raise ValueError("Expected a nonempty uint8 BGR frame")
    h, w = frame.shape[:2]
    ratio = 640 / max(h, w)
    width, height = max(1, round(w * ratio)), max(1, round(h * ratio))
    left, top = (640 - width) // 2, (640 - height) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[top:top + height, left:left + width] = cv2.resize(frame, (width, height))
    return canvas, (left, top, width, height, w, h)


def sigmoid(values):
    """Map logits to probabilities with bounded float32 exponentials."""
    return 1 / (1 + np.exp(-np.clip(values, -80, 80)))


def bind(outputs):
    """Bind the three anchor heads and prototype by unique NHWC shape.

    Args:
        outputs: Mapping of runtime output names to float32 arrays.

    Returns:
        Unbatched heads in stride order followed by the prototype.
    """
    if not isinstance(outputs, Mapping) or not all(isinstance(v, np.ndarray) for v in outputs.values()):
        raise ValueError("Expected a mapping of output tensors")
    expected = [(1, 640 // s, 640 // s, 351) for s in STRIDES] + [(1, 160, 160, 32)]
    if len(outputs) != len(expected):
        raise ValueError("Expected three anchor heads and one prototype")
    result = []
    for shape in expected:
        matches = [v for v in outputs.values() if v.shape == shape]
        if len(matches) != 1 or matches[0].dtype != np.float32 or not np.isfinite(matches[0]).all():
            raise ValueError(f"Expected one finite float32 NHWC tensor of shape {shape}")
        result.append(matches[0][0])
    return result


def decode(outputs, geometry, score=.001, nms=.6):
    """Decode a single COCO frame without performing inference or file I/O.

    Args:
        outputs: Three packed anchor heads and a prototype as accepted by bind.
        geometry: Six integer coordinates and dimensions returned by letterbox.
        score: Confidence threshold in [0, 1].
        nms: Class-wise IoU threshold in [0, 1].

    Returns:
        Original-image xyxy boxes, confidences, class IDs and binary ROI masks.
    """
    for name, value in (("score", score), ("nms", nms)):
        if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be a ratio in [0, 1]")
    if (not isinstance(geometry, (tuple, list)) or len(geometry) != 6
            or not all(isinstance(v, Integral) and not isinstance(v, bool) for v in geometry)):
        raise ValueError("Expected six integer letterbox parameters")
    left, top, width, height, w, h = geometry
    if (min(width, height, w, h) <= 0 or min(left, top) < 0
            or left + width > 640 or top + height > 640):
        raise ValueError("Invalid letterbox dimensions or padding")
    *heads, proto = bind(outputs)
    anchors = np.asarray(ANCHORS, np.float32).reshape(3, 3, 2)
    rows = []
    for stride, level, sizes in zip(STRIDES, heads, anchors):
        raw = level.reshape(*level.shape[:2], 3, 117).transpose(2, 0, 1, 3)
        a, y, x = np.where(sigmoid(raw[..., 4]) > score)
        pred = raw[a, y, x]
        ids = pred[:, 5:85].argmax(1)
        obj = sigmoid(pred[:, 4])
        conf = obj * sigmoid(pred[np.arange(len(ids)), ids + 5])
        xy = (sigmoid(pred[:, :2]) * 2 - .5 + np.stack((x, y), 1)) * stride
        half = (sigmoid(pred[:, 2:4]) * 2) ** 2 * sizes[a] / 2
        # YOLOv5 v7.0 NMS scales all channels after objectness, including mask coefficients.
        rows.append(np.column_stack((xy - half, xy + half, conf, ids, pred[:, 85:] * obj[:, None])))
    pred = np.concatenate(rows).astype(np.float32)
    pred = pred[pred[:, 4] > score]
    keep = np.asarray(classwise_nms(pred[:, :4], pred[:, 4], pred[:, 5].astype(int), nms), dtype=int)
    det = pred[keep[np.argsort(-pred[keep, 4], kind="stable")[:300]]]
    boxes = det[:, :4].copy()
    boxes[:, ::2] = np.clip((boxes[:, ::2] - left) * (w / width), 0, w)
    boxes[:, 1::2] = np.clip((boxes[:, 1::2] - top) * (h / height), 0, h)
    masks = []
    for row, box in zip(det, boxes):
        x1, y1, x2, y2 = box.astype(int)
        if x2 <= x1 or y2 <= y1:
            masks.append(np.zeros((0, 0), np.uint8))
            continue
        # Sample the prototype at original image pixel centres within each ROI.
        xs = ((np.arange(x1, x2, dtype=np.float32) + .5) * width / w + left) / 4 - .5
        ys = ((np.arange(y1, y2, dtype=np.float32) + .5) * height / h + top) / 4 - .5
        # Match OpenCV 4 remap on the boards. OpenCV 5 can interpolate at
        # unrounded positions, changing pixels near the mask threshold.
        xs = np.rint(xs * 32) / 32
        ys = np.rint(ys * 32) / 32
        prob = sigmoid(proto @ row[6:])
        roi = cv2.remap(prob, *np.meshgrid(xs, ys), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        masks.append((roi > .5).astype(np.uint8))
    return boxes, det[:, 4], det[:, 5].astype(int), masks
