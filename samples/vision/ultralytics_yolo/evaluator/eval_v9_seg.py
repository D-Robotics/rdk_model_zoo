# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate closed-set YOLOv9 segmentation on COCO val2017."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.evaluator.ltrb_predictor import NMS, encode_instance_mask, predictor

CONF = 0.001


def ordered_categories(truth, manifest):
    categories = sorted(truth.getCatIds())
    if len(categories) != 80 or manifest["labels"] != [truth.cats[i]["name"] for i in categories]:
        raise ValueError("Label order must exactly match COCO's 80 categories")
    return categories


def evaluate(args):
    from pycocotools.coco import COCO

    annotation = args.root / "annotations/instances_val2017.json"
    if args.capture_only:
        # Keep image and category metadata, leaving ground-truth masks on the host.
        data = json.loads(annotation.read_bytes())
        truth = COCO()
        truth.dataset = dict(images=data["images"], categories=data["categories"])
        del data
        truth.createIndex()
    else:
        truth = COCO(str(annotation))
    manifest = json.loads(args.manifest.read_text())
    closed = manifest["mode"] == "closed-set"
    if not closed or manifest["variant"] not in {"yolov9c-seg", "yolov9e-seg"}:
        raise ValueError("Unexpected closed-set segmentation variant")
    categories = ordered_categories(truth, manifest)
    ids = sorted(truth.getImgIds())
    if len(ids) != 5000:
        raise ValueError("Expected the full 5000-image COCO val2017 split")
    model_sha = file_digest(args.model)
    if args.backend == "onnx" and manifest["onnx_sha256"] != model_sha:
        raise ValueError("Segmentation manifest and ONNX differ")
    predict = predictor(args, classes=80, conf=CONF)
    args.output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(annotation.read_bytes())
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
                  backend=args.backend, model_sha256=model_sha, score_threshold=CONF, nms_threshold=NMS)
    scores.update(variant=manifest["variant"], checkpoint_sha256=manifest["checkpoint_sha256"],
                  onnx_sha256=manifest["onnx_sha256"])
    scores["records_sha256"] = file_digest(records)
    (args.output / "capture.json").write_text(json.dumps(scores, indent=2))
    if not args.capture_only:
        score_records(truth, records, scores)


def file_digest(path):
    """Hash the model or prediction stream without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_capture(directory, root):
    """Verify a complete board capture against the host validation set."""
    from pycocotools.coco import COCO

    scores = json.loads((directory / "capture.json").read_text())
    annotation = root / "annotations/instances_val2017.json"
    truth = COCO(str(annotation))
    ids = sorted(truth.getImgIds())
    if len(ids) != 5000 or scores["images"] != len(ids) or scores["dataset"] != "COCO val2017":
        raise ValueError("Expected a full COCO val2017 capture")
    digest = hashlib.sha256(annotation.read_bytes())
    for image_id in ids:
        path = root / "val2017" / truth.imgs[image_id]["file_name"]
        digest.update(path.name.encode() + hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != scores["dataset_sha256"]:
        raise ValueError("COCO images or annotations differ from capture")
    score_records(truth, directory / "records.jsonl", scores)


def score_records(truth, records, scores):
    """Compute COCO box and mask AP from the same verified predictions."""
    if file_digest(records) != scores["records_sha256"]:
        raise ValueError("Prediction digest mismatch")
    from pycocotools.cocoeval import COCOeval

    for kind, metric in (("bbox", "box_ap"), ("segm", "mask_ap")):
        rows = []
        with records.open() as stream:
            for line in stream:
                row = json.loads(line)
                if kind == "bbox":
                    del row["segm"]
                else:
                    del row["bbox"]
                    row["segmentation"] = row.pop("segm")
                rows.append(row)
        if not rows:
            raise ValueError("No segmentation predictions")
        validator = COCOeval(truth, truth.loadRes(rows), kind)
        validator.evaluate()
        validator.accumulate()
        validator.summarize()
        scores[metric] = float(validator.stats[0])
        del rows, validator
    (records.parent / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    if sys.argv[1:2] == ["score"]:
        parser.add_argument("command", choices=["score"])
        parser.add_argument("capture", type=Path)
        args = parser.parse_args()
        score_capture(args.capture, args.root)
        sys.exit(0)
    parser.add_argument("--capture-only", action="store_true", help="Save predictions for host scoring")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--roles", type=Path)
    parser.add_argument("--backend", required=True, choices=("onnx", "x5", "s100", "s100p", "s600"))
    parser.set_defaults(size=640)
    evaluate(parser.parse_args())
