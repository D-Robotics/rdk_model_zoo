# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Class-agnostic FastSAM mask proposals on COCO val2017, without prompt filtering."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.evaluator.eval_yolo_seg import encode_instance_mask
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from samples.vision.ultralytics_yolo.runtime.python.detect import resize_with_transform
from samples.vision.ultralytics_yolo.runtime.python.segment import (
    LTRBSegmentationContract, YOLO26Seg, YOLO26SegConfig, decode_segmentation,
)

CONF, NMS = 0.25, 0.7


def predictor(args, classes=1, conf=CONF):
    size = args.size
    keys = LTRBSegmentationContract(classes=classes).required_roles
    names = json.loads(args.roles.read_text()) if args.roles else {k: k for k in keys}
    if set(names) != set(keys) or len(set(names.values())) != len(keys):
        raise ValueError("Expected distinct segmentation outputs")
    contract = LTRBSegmentationContract(classes=classes, output_roles=names)
    if args.backend != "onnx":
        return YOLO26Seg(YOLO26SegConfig(str(args.model), classes_num=classes, input_shape=(size, size),
                         contract=contract, platform=resolve_platform(args.backend),
                         score_thres=conf, nms_thres=NMS)).predict
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(args.model), options, providers=["CPUExecutionProvider"])
    image, = session.get_inputs()
    if image.shape != [1, 3, size, size] or set(names.values()) != {o.name for o in session.get_outputs()}:
        raise ValueError("Unexpected input size or segmentation tensor names")

    def predict(frame):
        canvas, transform = resize_with_transform(frame, (size, size))
        rgb = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        raw = session.run(list(names.values()), {image.name: rgb})
        return decode_segmentation(dict(zip(names, raw)), contract, transform, conf, NMS)
    return predict


def proposals(image, frame, output):
    boxes, scores, classes, masks = output
    if not len(boxes) == len(scores) == len(classes) == len(masks) or np.any(classes != 0):
        raise ValueError("Invalid class-agnostic instance output")
    h, w = frame.shape[:2]
    for index in np.argsort(-scores, kind="stable")[:100]:
        # COCOeval pools categories via useCats=0. A valid placeholder ID is required by loadRes.
        yield dict(image_id=image, category_id=1, score=float(scores[index]),
                   segmentation=encode_instance_mask(np.asarray(masks[index], np.uint8), boxes[index], w, h))


def evaluate(args):
    from pycocotools.coco import COCO

    annotation = args.root / "annotations/instances_val2017.json"
    dataset = COCO(str(annotation))
    ids = sorted(dataset.getImgIds())
    if len(ids) != 5000 or not 0 <= args.limit <= len(ids):
        raise ValueError("Expected all 5000 COCO val2017 images and a valid limit")
    ids = ids[:args.limit or len(ids)]
    digest = hashlib.sha256(annotation.read_bytes())
    predict = predictor(args)
    args.output.mkdir(parents=True, exist_ok=False)
    records = args.output / "masks.jsonl"
    with records.open("x") as stream:
        for i, image in enumerate(ids, 1):
            path = args.root / "val2017" / dataset.imgs[image]["file_name"]
            data = path.read_bytes()
            digest.update(path.name.encode() + hashlib.sha256(data).digest())
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(path)
            for row in proposals(image, frame, predict(frame)):
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(ids)}", flush=True)
    meta = dict(dataset="COCO val2017", images=len(ids), full_split=len(ids) == 5000,
                dataset_sha256=digest.hexdigest(), model_sha256=file_digest(args.model),
                records_sha256=file_digest(records), backend=args.backend, size=args.size,
                conf=CONF, nms=NMS, useCats=0)
    with (args.output / "capture.json").open("x") as stream:
        json.dump(meta, stream, allow_nan=False, indent=2)
    if not args.capture_only:
        score_masks(dataset, ids, records, meta)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def read_masks(records, ids, images):
    counts = dict.fromkeys(ids, 0)
    with records.open() as stream:
        for line in stream:
            row = json.loads(line)
            image = row["image_id"]
            if image not in counts or row["category_id"] != 1 or not 0 <= row["score"] <= 1:
                raise ValueError("Invalid FastSAM detection")
            counts[image] += 1
            expected = [images[image]["height"], images[image]["width"]]
            if counts[image] > 100 or row["segmentation"]["size"] != expected:
                raise ValueError("Invalid proposal count or mask dimensions")
            yield row


def score_masks(dataset, ids, records, meta):
    if file_digest(records) != meta["records_sha256"]:
        raise ValueError("FastSAM prediction digest mismatch")
    from pycocotools.cocoeval import COCOeval

    detections = list(read_masks(records, ids, dataset.imgs))
    if not detections:
        raise ValueError("No FastSAM proposals")
    evaluator = COCOeval(dataset, dataset.loadRes(detections), "segm")
    evaluator.params.useCats = 0
    evaluator.params.imgIds = ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    result = dict(meta, mask_ap=float(evaluator.stats[0]), mask_ar100=float(evaluator.stats[8]))
    with records.with_name("metrics.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)


def score_capture(directory, root):
    from pycocotools.coco import COCO

    meta = json.loads((directory / "capture.json").read_text())
    annotation = root / "annotations/instances_val2017.json"
    dataset = COCO(str(annotation))
    ids = sorted(dataset.getImgIds())
    if (len(ids) != 5000 or meta["images"] != 5000 or meta["full_split"] is not True
            or meta["dataset"] != "COCO val2017" or meta["size"] not in (640, 1024)
            or (meta["conf"], meta["nms"], meta["useCats"]) != (CONF, NMS, 0)):
        raise ValueError("Expected a full FastSAM COCO val2017 capture")
    digest = hashlib.sha256(annotation.read_bytes())
    for image in ids:
        path = root / "val2017" / dataset.imgs[image]["file_name"]
        digest.update(path.name.encode() + hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != meta["dataset_sha256"]:
        raise ValueError("COCO images or annotations differ from capture")
    score_masks(dataset, ids, directory / "masks.jsonl", meta)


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
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--size", required=True, type=int, choices=(640, 1024))
    parser.add_argument("--backend", required=True, choices=("onnx", "x5", "s100", "s100p", "s600"))
    parser.add_argument("--roles", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.capture_only and args.limit:
        parser.error("--capture-only requires the full validation split")
    evaluate(args)
