# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Check direct-LTRB heads against a detector prediction tensor."""
import numpy as np


def check_predictions(xywh, scores, reference, *, strict):
    import torch

    # All scores matter. Include every location accepted on either side of
    # the evaluator threshold so a threshold crossing cannot hide a bad box.
    torch.testing.assert_close(scores, reference[:, 4:], atol=1e-4, rtol=1e-4)
    active = torch.maximum(scores, reference[:, 4:]).amax(1, keepdim=True) >= .001
    selected = active.expand_as(xywh)
    delta = (xywh - reference[:, :4]).abs()
    print("all_box_max_px", delta.max().item(), "active_locations", int(active.sum()),
          "active_box_max_px", delta[selected].max().item() if selected.any() else None,
          "score_max_abs", (scores - reference[:, 4:]).abs().max().item())
    torch.testing.assert_close(xywh[selected], reference[:, :4][selected], atol=.03, rtol=1e-4)
    if strict:
        torch.testing.assert_close(xywh, reference[:, :4], atol=.03, rtol=1e-4)
    elif delta.max() > .5:
        raise ValueError("COCO background coordinate drift exceeds half a pixel")


def verify(raw, reference, strides, *, strict=False, classes=80):
    if classes not in (1, 10, 80, 601):
        raise ValueError("Unsupported detection class count")
    levels_expected = tuple(strides.tolist() if hasattr(strides, "tolist") else strides)
    if levels_expected not in ((16, 32), (8, 16, 32), (8, 16, 32, 64)):
        raise ValueError("Unsupported detection pyramid")
    if len(raw) != 2 * len(levels_expected):
        raise ValueError("Expected class and box outputs at each stride")
    size = 1280 if 64 in levels_expected else 640
    for i, t in enumerate(raw):
        side = size // int(levels_expected[i // 2])
        if t.shape != (1, side, side, (classes, 4)[i % 2]) or not np.isfinite(t).all():
            raise ValueError(f"Invalid detector head {i}")
    expected = (1, classes + 4, sum((size // int(s)) ** 2 for s in levels_expected))
    if tuple(reference.shape) != expected:
        raise ValueError(f"Expected reference shape {expected}")
    import torch
    from ultralytics.utils.tal import dist2bbox, make_anchors

    reference = torch.as_tensor(reference).detach().cpu()
    if not torch.isfinite(reference).all():
        raise ValueError("Non-finite detector reference")
    levels = [torch.from_numpy(t).permute(0, 3, 1, 2) for t in raw]
    anchors, scales = make_anchors(levels[::2], levels_expected, 0.5)
    scores, boxes = [torch.cat([t.flatten(2) for t in levels[i::2]], 2) for i in range(2)]
    xywh = dist2bbox(boxes, anchors.T, xywh=True, dim=1) * scales.T
    check_predictions(xywh, scores.sigmoid(), reference, strict=strict)
