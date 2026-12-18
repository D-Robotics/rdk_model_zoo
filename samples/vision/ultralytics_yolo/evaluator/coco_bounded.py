# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Score image-ordered detections with the stock COCO bbox protocol, one class at a time."""
from collections import defaultdict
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


def evaluate(model, root, backend, out):
    """Run a dense LTRB detector, retaining all post-NMS detections in a compressed archive."""
    import gzip
    import hashlib
    import json

    import cv2
    from pycocotools.coco import COCO

    from samples.vision.ultralytics_yolo.evaluator.eval_yolo26_coco import NMS, SCORE, SIZE, float_predictor

    annotation = root / "annotations/instances_val2017.json"
    truth = COCO(str(annotation))
    images, categories = sorted(truth.imgs), sorted(truth.cats)
    if len(images) != 5000 or len(categories) != 80:
        raise ValueError("Expected all 5000 COCO val2017 images and 80 classes")
    if backend == "onnx":
        predict = float_predictor(model)
    else:
        from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
        from samples.vision.ultralytics_yolo.runtime.python.detect import YOLO26Detect, YOLO26DetectConfig
        config = YOLO26DetectConfig(model_path=str(model), platform=resolve_platform(backend),
                                    input_shape=SIZE, strides=[8, 16, 32], score_thres=SCORE, nms_thres=NMS)
        predict = YOLO26Detect(config).predict

    out.mkdir(parents=True, exist_ok=False)
    dataset = hashlib.sha256()
    records = hashlib.sha256()

    def detections():
        with gzip.open(out / "predictions.jsonl.gz", "wb", compresslevel=1) as stream:
            for index, image in enumerate(images, 1):
                name = truth.imgs[image]["file_name"]
                data = (root / "val2017" / name).read_bytes()
                dataset.update(name.encode() + hashlib.sha256(data).digest())
                frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    raise ValueError(name)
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

    evaluator = score_ordered(truth, detections(), scratch=out)
    receipt = dict(dataset="COCO val2017", images=len(images), dataset_sha256=dataset.hexdigest(),
                   annotation_sha256=hashlib.sha256(annotation.read_bytes()).hexdigest(),
                   model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(), backend=backend,
                   score_threshold=SCORE, nms_threshold=NMS, predictions_jsonl_sha256=records.hexdigest(),
                   box_ap=float(evaluator.stats[0]), ap50=float(evaluator.stats[1]), ap75=float(evaluator.stats[2]))
    (out / "metrics.json").write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--backend", choices=["onnx", "x5", "s100", "s100p", "s600"], default="onnx")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.model, args.root, args.backend, args.output_dir)
