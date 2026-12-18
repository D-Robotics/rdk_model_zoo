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
        raise ValueError("Prompt order must exactly match COCO's 80 categories")
    return categories


def evaluate(args):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    annotation = args.root / "annotations/instances_val2017.json"
    truth = COCO(str(annotation))
    manifest = json.loads(args.manifest.read_text())
    closed = manifest["mode"] == "closed-set"
    if not closed or manifest["variant"] not in {"yolov9c-seg", "yolov9e-seg"}:
        raise ValueError("Unexpected closed-set segmentation variant")
    categories = ordered_categories(truth, manifest)
    ids = sorted(truth.getImgIds())
    if len(ids) != 5000:
        raise ValueError("Expected the full 5000-image COCO val2017 split")
    model_sha = hashlib.sha256(args.model.read_bytes()).hexdigest()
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
    (args.output / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--roles", type=Path)
    parser.add_argument("--backend", required=True, choices=("onnx", "x5", "s100", "s100p", "s600"))
    parser.set_defaults(size=640)
    evaluate(parser.parse_args())
