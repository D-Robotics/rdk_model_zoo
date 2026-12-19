# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Score image-ordered detections with the stock COCO bbox protocol, one class at a time."""
from collections import defaultdict, deque
import gzip
import hashlib
import json
from contextlib import ExitStack
from itertools import groupby
from operator import itemgetter
import math
import struct
import tempfile

import numpy as np

_ROW = struct.Struct("<q5d")


def _detections(truth, category, stream):
    from pycocotools.coco import COCO

    stream.seek(0)
    predictions = []
    for data in iter(lambda: stream.read(_ROW.size), b""):
        image, score, *box = _ROW.unpack(data)
        predictions.append(dict(image_id=image, category_id=category, bbox=box, score=score))
    if predictions:
        return truth.loadRes(predictions)
    empty = COCO()
    empty.dataset = dict(images=truth.dataset["images"], categories=truth.dataset["categories"],
                         annotations=[])
    empty.createIndex()
    return empty


def score_ordered(truth, predictions, *, scratch=None):
    """Keep COCO's stable maxDets prefix per (image, class) after all model postprocessing."""
    from pycocotools.cocoeval import COCOeval

    summary = COCOeval(truth, iouType="bbox")
    categories = summary.params.catIds
    limit = max(summary.params.maxDets)
    seen = set()
    parts = []
    with ExitStack() as stack:
        files = {c: stack.enter_context(tempfile.TemporaryFile(dir=scratch)) for c in categories}
        for image, rows in groupby(predictions, itemgetter("image_id")):
            if image not in truth.imgs or image in seen:
                raise ValueError("Unknown image or noncontiguous image records")
            seen.add(image)
            groups = defaultdict(list)
            for row in rows:
                category = row["category_id"]
                score, box = row["score"], row["bbox"]
                if category not in files or len(box) != 4 or not all(map(math.isfinite, [score, *box])):
                    raise ValueError("Invalid COCO detection")
                groups[category].append((score, box))
            for category, group in groups.items():
                group.sort(key=itemgetter(0), reverse=True)
                for score, box in group[:limit]:
                    files[category].write(_ROW.pack(image, score, *box))
        if not seen:
            raise ValueError("Empty prediction set")
        for category, stream in files.items():
            evaluator = COCOeval(truth, _detections(truth, category, stream), "bbox")
            evaluator.params.catIds = [category]
            evaluator.evaluate()
            evaluator.accumulate()
            parts.append(evaluator.eval)
            del evaluator

    # Concatenate the class axes before averaging, retaining COCO's -1 entries
    # for absent ground truth in a class or area range.
    summary.eval = dict(parts[0], params=summary.params)
    for key, axis in (("precision", 2), ("scores", 2), ("recall", 1)):
        summary.eval[key] = np.concatenate([p[key] for p in parts], axis=axis)
    summary.eval["counts"] = list(summary.eval["precision"].shape)
    summary.summarize()
    return summary


def _archive_rows(archive, expected):
    digest = hashlib.sha256()
    previous = -1
    with gzip.open(archive, "rb") as stream:
        for line in stream:
            digest.update(line)
            row = json.loads(line)
            image, score, box = row["image_id"], row["score"], row["bbox"]
            if (type(image) is not int or image < previous or type(row["category_id"]) is not int
                    or not isinstance(box, list) or len(box) != 4
                    or any(type(v) not in (float, int) or not math.isfinite(v) for v in [score, *box])
                    or not 0 <= score <= 1 or min(box[2:]) < 0):
                raise ValueError("Invalid capture row")
            previous = image
            yield row
    if digest.hexdigest() != expected:
        raise ValueError("Prediction digest mismatch")


def evaluate(model, root, backend, out, *, capture_only=False, score_capture=False):
    """Capture dense LTRB predictions, score a capture, or do both in one pass."""
    import cv2
    from pycocotools.coco import COCO

    from samples.vision.ultralytics_yolo.evaluator.eval_yolo26_coco import NMS, SCORE, SIZE, float_predictor

    if capture_only and score_capture:
        raise ValueError("Choose one mode")
    annotation = root / "annotations/instances_val2017.json"
    truth = COCO(str(annotation))
    images, categories = sorted(truth.imgs), sorted(truth.cats)
    if len(images) != 5000 or len(categories) != 80:
        raise ValueError("Expected all 5000 COCO val2017 images and 80 classes")
    dataset = hashlib.sha256()
    archive = out / "predictions.jsonl.gz"
    receipt = dict(dataset="COCO val2017", images=len(images), backend=backend,
                   annotation_sha256=hashlib.sha256(annotation.read_bytes()).hexdigest(),
                   model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                   score_threshold=SCORE, nms_threshold=NMS)

    def read_image(image):
        name = truth.imgs[image]["file_name"]
        data = (root / "val2017" / name).read_bytes()
        dataset.update(name.encode() + hashlib.sha256(data).digest())
        return data

    if score_capture:
        capture = json.loads((out / "capture.json").read_text())
        for image in images:
            read_image(image)
        receipt.update(dataset_sha256=dataset.hexdigest(),
                       predictions_jsonl_sha256=capture["predictions_jsonl_sha256"])
        if receipt != capture:
            raise ValueError("Capture metadata mismatch")
        rows = _archive_rows(archive, receipt["predictions_jsonl_sha256"])
        _write_metrics(out, receipt, score_ordered(truth, rows, scratch=out))
        return

    if backend == "onnx":
        predict = float_predictor(model)
    else:
        from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
        from samples.vision.ultralytics_yolo.runtime.python.detect import YOLO26Detect, YOLO26DetectConfig
        config = YOLO26DetectConfig(model_path=str(model), platform=resolve_platform(backend),
                                    input_shape=SIZE, strides=[8, 16, 32], score_thres=SCORE, nms_thres=NMS)
        predict = YOLO26Detect(config).predict

    out.mkdir(parents=True, exist_ok=False)
    records = hashlib.sha256()

    def detections():
        with gzip.open(archive, "wb", compresslevel=1) as stream:
            for index, image in enumerate(images, 1):
                data = read_image(image)
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(image)
                boxes, scores, labels = predict(frame)
                if not len(boxes) == len(scores) == len(labels):
                    raise ValueError("Mismatched detection counts")
                for box, confidence, label in zip(boxes, scores, labels):
                    x, y, right, bottom = map(float, box)
                    row = dict(image_id=image, category_id=categories[int(label)],
                               bbox=[x, y, right - x, bottom - y], score=float(confidence))
                    line = (json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode()
                    stream.write(line)
                    records.update(line)
                    yield row
                if index % 100 == 0:
                    print(f"{index}/5000", flush=True)

    if capture_only:
        deque(detections(), maxlen=0)
    else:
        evaluator = score_ordered(truth, detections(), scratch=out)
    receipt.update(dataset_sha256=dataset.hexdigest(), predictions_jsonl_sha256=records.hexdigest())
    if capture_only:
        (out / "capture.json").write_text(json.dumps(receipt, indent=2) + "\n")
    else:
        _write_metrics(out, receipt, evaluator)


def _write_metrics(out, receipt, evaluator):
    metrics = dict(receipt, box_ap=float(evaluator.stats[0]), ap50=float(evaluator.stats[1]),
                   ap75=float(evaluator.stats[2]))
    payload = json.dumps(metrics, allow_nan=False, indent=2) + "\n"
    with (out / "metrics.json").open("x") as stream:
        stream.write(payload)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--backend", choices=["onnx", "x5", "s100", "s100p", "s600"], default="onnx")
    parser.add_argument("--output-dir", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--capture-only", action="store_true")
    modes.add_argument("--score-capture", action="store_true")
    args = parser.parse_args()
    evaluate(args.model, args.root, args.backend, args.output_dir,
             capture_only=args.capture_only, score_capture=args.score_capture)
