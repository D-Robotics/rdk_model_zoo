# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Supplemental word-box Hmean on a complete scene-text capture."""
import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np

from ..runtime.python.cli import PLATFORMS
from .eval_rotated_split import CONF, NMS, SPLITS, file_digest


def polygon(box):
    x, y, w, h, angle = box
    if not all(map(math.isfinite, box)) or min(w, h) <= 0:
        raise ValueError("Invalid rotated rectangle")
    return cv2.boxPoints(((x, y), (w, h), math.degrees(angle)))


def _matches(truth, predictions, confidence):
    """Return a mask in annotation order and the number of retained predictions."""
    if any(len(row) != 6 or row[0] != 0 for row in truth):
        raise ValueError("Expected single-class ground truth")
    if not CONF <= confidence <= 1.0:
        raise ValueError(f"Confidence must be between capture threshold {CONF} and 1")
    boxes = [polygon(row[1:]) for row in truth]
    if boxes:
        points = np.asarray(boxes)
        low, high = points.min(axis=1), points.max(axis=1)
        areas = [cv2.contourArea(box) for box in boxes]
    available = np.ones(len(boxes), dtype=bool)
    kept = 0
    for row in sorted(predictions, key=lambda r: -r[1]):
        if len(row) != 7 or row[0] != 0 or not 0 <= row[1] <= 1:
            raise ValueError("Invalid scene-text prediction")
        if row[1] < confidence:
            continue
        pred = polygon(row[2:])
        kept += 1
        if not boxes:
            continue
        overlap = (high > pred.min(axis=0)) & (low < pred.max(axis=0))
        candidates = np.flatnonzero(available & overlap.all(axis=1))
        best, index = 0.0, None
        area = cv2.contourArea(pred)
        for i in candidates:
            intersection, _ = cv2.intersectConvexConvex(pred, boxes[i])
            if intersection <= 0:
                continue
            iou = intersection / (area + areas[i] - intersection)
            if iou > best:
                best, index = iou, i
        if best >= 0.5:
            available[index] = False
    return ~available, kept


def counts(truth, predictions, confidence=0.5):
    """Return matched, predicted, and annotated word counts for one image."""
    mask, kept = _matches(truth, predictions, confidence)
    return int(mask.sum()), kept, len(mask)


def summary(matched, kept, labels):
    return dict(matched=matched, predictions=kept, annotations=labels,
                precision=matched / kept if kept else 0.0,
                recall=matched / labels if labels else 0.0,
                hmean=2 * matched / (kept + labels) if kept + labels else 0.0)


def _capture(directory):
    meta = json.loads((directory / "capture.json").read_text())
    records = directory / "records.jsonl"
    size, _, splits = SPLITS["scene-text"]
    expected = {folder: n for folder, _, n in splits}
    if (meta["dataset"] != "scene-text" or meta["images"] != sum(expected.values())
            or meta["size"] != size or meta["conf"] != CONF or meta["nms"] != NMS
            or meta["max_det"] != 300 or meta["records_sha256"] != file_digest(records)):
        raise ValueError("Unexpected scene-text capture protocol or digest")
    return meta, records, expected


def evaluate(directory, confidence=0.5, reference=None):
    meta, records, expected = _capture(directory)
    paired = {}
    if reference is not None:
        ref, ref_records, _ = _capture(reference)
        if (meta.get("backend") != "board" or ref.get("backend") != "onnx"
                or not meta.get("dataset_sha256") or meta["dataset_sha256"] != ref.get("dataset_sha256")
                or meta.get("target") not in PLATFORMS or ref.get("target") not in PLATFORMS
                or PLATFORMS[meta["target"]].family != PLATFORMS[ref["target"]].family):
            raise ValueError("Expected matching board and ONNX captures")
        paired = {folder: np.zeros(4, dtype=np.int64) for folder in expected}
    totals = {folder: [0, 0, 0] for folder in expected}
    seen = set()
    with records.open() as stream, (ref_records.open() if paired else nullcontext()) as baseline:
        for line in stream:
            item = json.loads(line)
            name = item["image"]
            folder = str(Path(name).parent)
            if folder not in expected or name in seen or len(item["predictions"]) > 300:
                raise ValueError("Unexpected image, duplicate, or too many predictions")
            seen.add(name)
            expected[folder] -= 1
            truth = item["truth"]
            if paired:
                other = json.loads(next(baseline, "null"))
                if (not other or other["image"] != name or len(other["truth"]) != len(truth)
                        or len(other["predictions"]) > 300):
                    raise ValueError("Reference images or annotations differ")
                # OpenCV versions can encode the same rectangle with different angles.
                truth = other["truth"]
                prior, _ = _matches(truth, other["predictions"], confidence)
            hits, kept = _matches(truth, item["predictions"], confidence)
            if paired:
                paired[folder] += np.bincount(2 * prior + hits, minlength=4)
            for i, value in enumerate((int(hits.sum()), kept, len(hits))):
                totals[folder][i] += value
        if paired and next(baseline, None) is not None:
            raise ValueError("Extra reference images")
    if any(expected.values()):
        raise ValueError("Incomplete scene-text split")
    if paired:
        keys = ("neither", "board_only", "onnx_only", "both")
        meta["paired_annotations"] = {
            "reference_target": ref["target"],
            "reference_model_sha256": ref["model_sha256"],
            "reference_records_sha256": ref["records_sha256"],
            "annotation_source": "onnx",
            "combined": dict(zip(keys, sum(paired.values()).tolist())),
            "subsets": {k: dict(zip(keys, v.tolist())) for k, v in paired.items()},
        }
    return dict(meta, metric="word-box Hmean", confidence_threshold=confidence, polygon_iou_threshold=0.5,
                combined=summary(*map(sum, zip(*totals.values()))),
                subsets={key: summary(*values) for key, values in totals.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--confidence", type=float, default=0.5,
                        help=f"Diagnostic score cutoff in [{CONF}, 1] (default: 0.5)")
    parser.add_argument("--reference", type=Path, help="Use this ONNX capture for both annotations and comparison")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.capture, args.confidence, args.reference), indent=2, allow_nan=False))
