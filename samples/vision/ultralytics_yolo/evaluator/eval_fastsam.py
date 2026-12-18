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
    from pycocotools.cocoeval import COCOeval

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
    with records.open() as stream:
        detections = [json.loads(line) for line in stream]
    if not detections:
        raise ValueError("No FastSAM proposals")
    evaluator = COCOeval(dataset, dataset.loadRes(detections), "segm")
    evaluator.params.useCats = 0
    evaluator.params.imgIds = ids
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    result = dict(dataset="COCO val2017", images=len(ids), full_split=len(ids) == 5000,
                  dataset_sha256=digest.hexdigest(), model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  backend=args.backend, size=args.size, conf=CONF, nms=NMS, useCats=0,
                  mask_ap=float(evaluator.stats[0]), mask_ar100=float(evaluator.stats[8]))
    with (args.output / "metrics.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--size", required=True, type=int, choices=(640, 1024))
    parser.add_argument("--backend", required=True, choices=("onnx", "x5", "s100", "s100p", "s600"))
    parser.add_argument("--roles", type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    evaluate(parser.parse_args())
