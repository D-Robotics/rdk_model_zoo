# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Objects365v1 one-to-one output selection, shared by detection and masks."""
import numpy as np


def select_objects365(outputs, threshold, *, segment=False):
    """Rank cell/class pairs globally. Multiple labels can share one cell."""
    if not 0 < threshold < 1:
        raise ValueError("Expected a score threshold between zero and one")
    cutoff = np.log(threshold / (1 - threshold))
    candidates = []
    channels = {"cls": 365, "box": 4}
    if segment:
        channels["mces"] = 32
    for stride in (8, 16, 32):
        side = 640 // stride
        for key, width in channels.items():
            a = np.asarray(outputs[f"{key}_{stride}"])
            if (a.shape != (1, side, side, width) or a.dtype.kind != "f"
                    or not np.isfinite(a).all()):
                raise ValueError(f"Invalid Objects365 {key} at stride {stride}")
        logits = outputs[f"cls_{stride}"].reshape(-1)
        indices = np.flatnonzero(logits > cutoff)
        top = indices[np.argsort(-logits[indices], kind="stable")[:300]]
        candidates.extend((float(logits[i]), stride, int(i)) for i in top)
    candidates.sort(key=lambda row: -row[0])
    chosen = candidates[:300]
    boxes = np.empty((len(chosen), 4), np.float32)
    scores = np.empty(len(chosen), np.float32)
    ids = np.empty(len(chosen), np.int64)
    coefficients = np.empty((len(chosen), 32), np.float32) if segment else None
    for j, (logit, stride, index) in enumerate(chosen):
        cell, ids[j] = divmod(index, 365)
        y, x = divmod(cell, 640 // stride)
        left, top, right, bottom = outputs[f"box_{stride}"][0, y, x]
        boxes[j] = np.array([x + .5 - left, y + .5 - top,
                             x + .5 + right, y + .5 + bottom]) * stride
        scores[j] = 1 / (1 + np.exp(-logit))
        if segment:
            coefficients[j] = outputs[f"mces_{stride}"][0, y, x]
    return boxes, scores, ids, coefficients
