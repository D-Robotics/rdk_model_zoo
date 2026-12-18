# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""YOLOv5 v7 instance segmentation with three packed anchor levels."""
import cv2
import numpy as np

from samples.vision.yolov5.runtime.python.detection import ANCHORS, STRIDES, classwise_nms


def letterbox(frame):
    h, w = frame.shape[:2]
    ratio = 640 / max(h, w)
    width, height = max(1, round(w * ratio)), max(1, round(h * ratio))
    left, top = (640 - width) // 2, (640 - height) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[top:top + height, left:left + width] = cv2.resize(frame, (width, height))
    return canvas, (left, top, width, height, w, h)


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -80, 80)))


def bind(outputs):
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
        rows.append(np.column_stack((xy - half, xy + half, conf, ids, pred[:, 85:] * obj[:, None])))
    pred = np.concatenate(rows).astype(np.float32)
    pred = pred[pred[:, 4] > score]
    keep = np.asarray(classwise_nms(pred[:, :4], pred[:, 4], pred[:, 5].astype(int), nms), dtype=int)
    det = pred[keep[np.argsort(-pred[keep, 4], kind="stable")[:300]]]
    left, top, width, height, w, h = geometry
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
        prob = sigmoid(proto @ row[6:])
        roi = cv2.remap(prob, *np.meshgrid(xs, ys), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        masks.append((roi > .5).astype(np.uint8))
    return boxes, det[:, 4], det[:, 5].astype(int), masks
