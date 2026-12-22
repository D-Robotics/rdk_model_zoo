# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate YOLOv5 v7.0 instance segmentation on COCO val2017."""
"""Stream closed-set COCO mask predictions and score one category at a time."""
from collections import Counter
from math import isfinite
from contextlib import ExitStack
from tempfile import TemporaryDirectory
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .eval_common import file_digest
from .eval_yolo_seg import encode_instance_mask


def load_truth(annotation, capture_only):
    """Avoid keeping ground-truth masks resident during board inference."""
    from pycocotools.coco import COCO

    if not capture_only:
        return COCO(str(annotation))
    data = json.loads(annotation.read_bytes())
    truth = COCO()
    truth.dataset = dict(images=data["images"], categories=data["categories"])
    truth.createIndex()
    return truth


def capture_predictions(args, truth, manifest, variant, make_predictor, *, conf, nms, pad):
    """Write predictions in image order with input and output digests."""
    annotation = args.root / "annotations/instances_val2017.json"
    categories = sorted(truth.getCatIds())
    ids = sorted(truth.getImgIds())
    if len(ids) != 5000:
        raise ValueError("Expected the full 5000-image COCO val2017 split")
    model_sha = file_digest(args.model)
    if args.backend == "onnx" and manifest["onnx_sha256"] != model_sha:
        raise ValueError("Segmentation manifest and ONNX differ")
    predict = make_predictor(args)
    digest = hashlib.sha256()
    with annotation.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    records = args.output / "records.jsonl"
    with records.open("x") as stream:
        for i, image_id in enumerate(ids, 1):
            path = args.root / "val2017" / truth.imgs[image_id]["file_name"]
            data = path.read_bytes()
            digest.update(path.name.encode() + hashlib.sha256(data).digest())
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(path)
            height, width = frame.shape[:2]
            boxes, scores, labels, masks = predict(frame)
            for k in np.argsort(-scores, kind="stable")[:300]:
                x1, y1, x2, y2 = map(float, boxes[k])
                mask = encode_instance_mask(np.asarray(masks[k], np.uint8), boxes[k], width, height)
                record = dict(image_id=image_id, score=float(scores[k]), category_id=categories[int(labels[k])],
                              bbox=[x1, y1, x2 - x1, y2 - y1], segm=mask)
                stream.write(json.dumps(record, allow_nan=False) + "\n")
            if i % 100 == 0:
                print(f"{i}/5000", flush=True)
    scores = dict(dataset="COCO val2017", images=len(ids), dataset_sha256=digest.hexdigest(),
                  backend=args.backend, model_sha256=model_sha, score_threshold=conf, nms_threshold=nms)
    scores.update(variant=variant, checkpoint_sha256=manifest["checkpoint_sha256"],
                  onnx_sha256=manifest["onnx_sha256"], max_det=300, pad=pad)
    scores["records_sha256"] = file_digest(records)
    (args.output / "capture.json").write_text(json.dumps(scores, indent=2))
    return records, scores


def verified_capture(directory, root, *, conf, nms, pad):
    """Verify the captured split, frozen settings and dataset before scoring."""
    from pycocotools.coco import COCO

    scores = json.loads((directory / "capture.json").read_text())
    annotation = root / "annotations/instances_val2017.json"
    truth = COCO(str(annotation))
    ids = sorted(truth.getImgIds())
    if (len(ids) != 5000 or scores["images"] != len(ids) or scores["dataset"] != "COCO val2017"
            or scores.get("score_threshold") != conf or scores.get("nms_threshold") != nms
            or scores.get("max_det") != 300 or scores.get("pad") != pad):
        raise ValueError("Expected a full COCO val2017 capture")
    digest = hashlib.sha256()
    with annotation.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    for image_id in ids:
        path = root / "val2017" / truth.imgs[image_id]["file_name"]
        digest.update(path.name.encode() + bytes.fromhex(file_digest(path)))
    if digest.hexdigest() != scores["dataset_sha256"]:
        raise ValueError("COCO images or annotations differ from capture")
    return truth, directory / "records.jsonl", scores


def score_records(truth, records, scores):
    if file_digest(records) != scores["records_sha256"]:
        raise ValueError("Prediction digest mismatch")
    from pycocotools.cocoeval import COCOeval

    from pycocotools.coco import COCO
    from pycocotools.mask import area

    categories = sorted(truth.getCatIds())
    metrics = {"bbox": [], "segm": []}
    counts = Counter()
    images = Counter()
    with TemporaryDirectory(dir=records.parent) as tmp:
        files = {key: Path(tmp) / str(key) for key in categories}
        with ExitStack() as stack:
            streams = {key: stack.enter_context(path.open("wb")) for key, path in files.items()}
            with records.open("rb") as stream:
                for line in stream:
                    row = json.loads(line)
                    key = row["category_id"]
                    if key not in files or row["image_id"] not in truth.imgs:
                        raise ValueError("Unknown prediction category or image")
                    image = truth.imgs[row["image_id"]]
                    if (not 0 <= row["score"] <= 1 or len(row["bbox"]) != 4
                            or not all(map(isfinite, row["bbox"]))
                            or row["segm"]["size"] != [image["height"], image["width"]]
                            or not 0 <= int(area(row["segm"])) <= image["height"] * image["width"]):
                        raise ValueError("Invalid score, box or segmentation")
                    streams[key].write(line)
                    counts[key] += 1
                    images[row["image_id"]] += 1
        if max(images.values(), default=0) > 300:
            raise ValueError("Too many predictions for image")
        classes = []
        for key in categories:
            values = [key, truth.cats[key]["name"], counts[key]]
            for kind in metrics:
                rows = []
                with files[key].open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        if kind == "bbox":
                            del row["segm"]
                        else:
                            del row["bbox"]
                            row["segmentation"] = row.pop("segm")
                        rows.append(row)
                if rows:
                    detected = truth.loadRes(rows)
                else:
                    detected = COCO()
                    detected.dataset = {"images": truth.dataset["images"],
                                        "categories": truth.dataset["categories"], "annotations": []}
                    detected.createIndex()
                validator = COCOeval(truth, detected, kind)
                validator.params.catIds = [key]
                validator.evaluate()
                validator.accumulate()
                precision = validator.eval["precision"][:, :, 0, 0, -1]
                valid = precision[precision >= 0]
                values.append(float(valid.mean()) if valid.size else -1)
                metrics[kind].append(validator.eval)
                del validator, detected, rows
            classes.append(values)
    for kind, metric in (("bbox", "box_ap"), ("segm", "mask_ap")):
        summary = COCOeval(truth, iouType=kind)
        summary.eval = {"params": summary.params}
        for field, axis in (("precision", 2), ("recall", 1), ("scores", 2)):
            summary.eval[field] = np.concatenate([part[field] for part in metrics[kind]], axis=axis)
        summary.summarize()
        scores[metric] = float(summary.stats[0])
        scores[kind + "_stats"] = summary.stats.tolist()
    scores.update(records=sum(counts.values()), nonempty=len(images),
                  max_per_image=max(images.values(), default=0))
    with TemporaryDirectory(dir=records.parent) as tmp:
        stage = Path(tmp)
        with (stage / "classes.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["category_id", "category", "predictions", "box_ap", "mask_ap"])
            writer.writerows(classes)
        (stage / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False))
        (stage / "classes.csv").replace(records.parent / "classes.csv")
        (stage / "metrics.json").replace(records.parent / "metrics.json")
