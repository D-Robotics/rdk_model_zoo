# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Open Images V7 closed-set evaluation with Ultralytics YOLO detection AP.

All validation images count, including those with no boxes. The flat YOLO
protocol treats group boxes as ordinary boxes and does not expand ancestors.
It is distinct from the Google Open Images Challenge metric.
"""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.conversion.open_images import class_ids
from samples.vision.ultralytics_yolo.evaluator.eval_yolo26_coco import (
    SCORE, NMS, float_predictor, YOLO26Detect, YOLO26DetectConfig,
)

IMAGE_LIST = "validation-images-with-rotation.csv"
BOXES = "validation-annotations-bbox.csv"
PINS = {
    IMAGE_LIST: "ed93a0e121fe345effdfc7359b848dbc64a1ff6778c8c73563157cb500b33a17",
    BOXES: "d8bbd59410af14835d7733165a7bb8a3f0213981b22dd5077b0b9f7878991ff2",
}
COUNT = 41620


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1048576), b""):
            h.update(data)
    return h.hexdigest()


def contract(root, manifest):
    meta = json.loads(manifest.read_text())
    ids = class_ids(root / "class-descriptions-boxable.csv", meta["labels"])
    if meta["dataset"] != "Open Images V7" or ids != meta["label_ids"]:
        raise ValueError("Open Images label order mismatch")
    expected = {640: [8, 16, 32], 1280: [8, 16, 32, 64]}
    if meta["input_side"] not in expected or meta["strides"] != expected[meta["input_side"]]:
        raise ValueError("Invalid Open Images pyramid")
    for path, sha in PINS.items():
        if digest(root / path) != sha:
            raise ValueError(f"Expected the original Google file {path}")
    with (root / IMAGE_LIST).open(newline="") as f:
        keys = sorted(r["ImageID"] for r in csv.DictReader(f))
    if len(keys) != COUNT or len(set(keys)) != COUNT:
        raise ValueError("Incomplete validation split")
    return meta, keys


def detections(prediction, shape):
    boxes, scores, labels = map(np.asarray, prediction)
    if boxes.shape != (len(scores), 4) or scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("Invalid detection dimensions")
    if (not np.isfinite(boxes).all() or not np.isfinite(scores).all() or
            (scores < 0).any() or (scores > 1).any() or not np.issubdtype(labels.dtype, np.integer)
            or (labels < 0).any() or (labels >= 601).any()):
        raise ValueError("Invalid Open Images predictions")
    h, w = shape[:2]
    boxes = np.clip(boxes, 0, np.array([w, h, w, h], np.float32))
    keep = np.flatnonzero((boxes[:, 2:] > boxes[:, :2]).all(axis=1))
    keep = keep[np.argsort(-scores[keep], kind="stable")[:300]]
    return [boxes[keep].tolist(), scores[keep].tolist(), labels[keep].tolist()]


def capture(root, manifest, model, backend, directory, start, count):
    meta, keys = contract(root, manifest)
    if not 0 <= start < start + count <= COUNT:
        raise ValueError("Range outside validation split")
    sha = digest(model)
    size = (meta["input_side"],) * 2
    if backend == "onnx":
        if meta["onnx_sha256"] != sha:
            raise ValueError("ONNX digest mismatch")
        predict = float_predictor(model, size, tuple(meta["strides"]), classes=601)
    else:
        from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
        if meta["opset"] != (11 if backend == "x5" else 17):
            raise ValueError("Unexpected board export")
        predict = YOLO26Detect(YOLO26DetectConfig(
            model_path=str(model), platform=resolve_platform(backend), classes_num=601,
            input_shape=size, strides=meta["strides"], score_thres=SCORE, nms_thres=NMS))
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / f"{start:05d}-{count:05d}.jsonl.gz"
    tmp = path.with_suffix(".part")
    if path.exists():
        raise FileExistsError(path)
    header = dict(model_sha256=sha, manifest_sha256=digest(manifest), backend=backend,
                  score=SCORE, nms=NMS, max_det=300, start=start, count=count)
    with gzip.open(tmp, "xt", compresslevel=1) as f:
        print(json.dumps(header), file=f)
        for i in range(start, start + count):
            key = keys[i]
            data = (root / "validation" / (key + ".jpg")).read_bytes()
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Unreadable image {key}")
            record = [key, hashlib.sha256(data).hexdigest(), *frame.shape[:2],
                      *detections(predict(frame), frame.shape)]
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=f)
            if (i + 1) % 100 == 0:
                print(f"{i+1}/{COUNT}", flush=True)
    tmp.rename(path)


def score(root, manifest, directory, *, low_memory=False):
    """Score complete captures using the default or compact AP accumulator."""
    import torch
    import ultralytics
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import DetMetrics, box_iou

    meta, keys = contract(root, manifest)
    by_id = {mid: i for i, mid in enumerate(meta["label_ids"])}
    gt = defaultdict(list)
    with (root / BOXES).open(newline="") as f:
        for r in csv.DictReader(f):
            gt[r["ImageID"]].append([by_id[r["LabelName"]], *(
                float(r[k]) for k in ("XMin", "YMin", "XMax", "YMax"))])
    names = dict(enumerate(meta["labels"]))
    if low_memory:
        from samples.vision.ultralytics_yolo.evaluator.open_images_metrics import OpenImagesAPAccumulator

        metrics = OpenImagesAPAccumulator(names=names, capacity=COUNT * 300)
    else:
        metrics = DetMetrics(names=names)
    validator = BaseValidator.__new__(BaseValidator)
    validator.iouv = torch.linspace(.5, .95, 10)
    dataset = hashlib.sha256((root / BOXES).read_bytes())
    source = digest(manifest)
    idx = 0
    origin = None
    files = {}
    for path in sorted(directory.glob("*.jsonl.gz")):
        files[path.name] = digest(path)
        with gzip.open(path, "rt") as f:
            header = json.loads(next(f))
            start, count = header.pop("start"), header.pop("count")
            if start != idx or count <= 0 or start + count > COUNT:
                raise ValueError("Missing or overlapping range")
            if origin is None:
                origin = header
            if (origin != header or header["manifest_sha256"] != source or
                    (header["score"], header["nms"], header["max_det"]) != (SCORE, NMS, 300)):
                raise ValueError("Mixed evaluation configurations")
            for line in f:
                key, sha, h, w, boxes, scores, labels = json.loads(line)
                if idx >= start + count or key != keys[idx]:
                    raise ValueError("Unexpected image order")
                data = (root / "validation" / (key + ".jpg")).read_bytes()
                if hashlib.sha256(data).hexdigest() != sha:
                    raise ValueError("Validation image mismatch")
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None or frame.shape[:2] != (h, w) or any(type(x) is not int for x in labels):
                    raise ValueError("Invalid image dimensions or class index")
                dataset.update(key.encode() + bytes.fromhex(sha))
                boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
                labels = np.asarray(labels, np.int64)
                scores = np.asarray(scores, np.float32)
                if detections((boxes, scores, labels), (h, w)) != [boxes.tolist(), scores.tolist(), labels.tolist()]:
                    raise ValueError("Invalid capture")
                target = np.asarray(gt[key], np.float32).reshape(-1, 5)
                classes = target[:, 0].astype(np.int64)
                target[:, 1:] *= [w, h, w, h]
                iou = box_iou(torch.from_numpy(target[:, 1:]), torch.from_numpy(boxes))
                tp = validator.match_predictions(torch.from_numpy(labels), torch.from_numpy(classes), iou)
                metrics.update_stats(dict(tp=tp.numpy(), conf=scores, pred_cls=labels,
                                          target_cls=classes, target_img=np.unique(classes), im_name=key))
                idx += 1
            if idx != start + count:
                raise ValueError("Incomplete capture range")
    if idx != COUNT:
        raise ValueError("All 41,620 validation images are required")
    metrics.process()
    result = dict(**origin, dataset="Open Images V7", protocol="Ultralytics flat box AP",
                  version=ultralytics.__version__, images=idx, dataset_sha256=dataset.hexdigest(),
                  annotation_sha256=PINS[BOXES], onnx_sha256=meta["onnx_sha256"],
                  variant=meta["variant"], input_side=meta["input_side"], captures=files,
                  box_ap=float(metrics.box.map), ap50=float(metrics.box.map50), ap75=float(metrics.box.map75))
    (directory / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "score"))
    for key in ("root", "manifest", "directory"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--low-memory", action="store_true",
                        help="Use compact AP accumulation for score")
    parser.add_argument("--backend", choices=("onnx", "x5", "s100", "s100p", "s600"), default="onnx")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=COUNT)
    args = parser.parse_args()
    if args.action == "score":
        score(args.root, args.manifest, args.directory, low_memory=args.low_memory)
    elif args.low_memory:
        parser.error("--low-memory is only supported for score")
    elif args.model:
        capture(args.root, args.manifest, args.model, args.backend, args.directory, args.start, args.count)
    else:
        parser.error("--model is required for capture")
