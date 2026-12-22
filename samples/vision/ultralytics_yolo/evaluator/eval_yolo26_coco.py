# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Paired COCO val2017 evaluation for direct LTRB detectors."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.evaluator.eval_common import capture_directory, file_digest
from samples.vision.ultralytics_yolo.runtime.python.backend import LTRBDetectionContract
from samples.vision.ultralytics_yolo.runtime.python.detect import (
    YOLO26Detect, YOLO26DetectConfig, decode_ltrb, inverse_boxes, resize_with_transform,
)

VAL_IMAGES = 5000
VAL_CLASSES = 80
SIZE = (640, 640)
SCORE = 0.001
NMS = 0.70


PYRAMIDS = {"tiny": (16, 32), "p5": (8, 16, 32), "p6": (8, 16, 32, 64)}


def float_predictor(model, size=SIZE, strides=PYRAMIDS["p5"], *, classes=80):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    image, = session.get_inputs()
    if image.shape != [1, 3, *size]:
        raise ValueError("Expected a static NCHW image input")
    contract = LTRBDetectionContract(strides=strides, classes=classes)
    roles = {}
    for tensor in session.get_outputs():
        for stride in strides:
            for role, channels in (("cls", classes), ("box", 4)):
                if tensor.shape == [1, size[0] // stride, size[1] // stride, channels]:
                    roles[f"{role}_{stride}"] = tensor.name
    if len(set(roles.values())) != 2 * len(strides) or len(session.get_outputs()) != len(roles):
        raise ValueError("Expected one NHWC logit and distance pair per stride")

    def predict(frame):
        canvas, geometry = resize_with_transform(frame, size)
        rgb = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        values = session.run(list(roles.values()), {image.name: rgb})
        boxes, scores, ids = decode_ltrb(dict(zip(roles, values)), contract, input_size=size,
                                         score_thres=SCORE, nms_thres=NMS)
        return inverse_boxes(boxes, geometry), scores, ids

    return predict


def coco_rows(image_id, categories, outputs):
    """Discard boxes clipped entirely into letterbox padding on either backend."""
    boxes, scores, labels = outputs
    if not len(boxes) == len(scores) == len(labels):
        raise ValueError("Mismatched detection outputs")
    for box, confidence, label in zip(boxes, scores, labels):
        x, y, right, bottom = map(float, box)
        if (not 0 <= int(label) < len(categories) or int(label) != label
                or not 0 <= confidence <= 1 or not np.isfinite(box).all()
                or x > right or y > bottom):
            raise ValueError("Invalid COCO detection")
        if x == right or y == bottom:
            continue
        yield dict(image_id=image_id, category_id=categories[int(label)],
                   bbox=[x, y, right - x, bottom - y], score=float(confidence))


def evaluate(model, root, backend, out, *, capture_only=False, ltrb_pyramid="p5"):
    with capture_directory(out) as stage:
        _evaluate(model, root, backend, stage, capture_only, ltrb_pyramid)


def _evaluate(model, root, backend, out, capture_only, ltrb_pyramid):
    strides = PYRAMIDS[ltrb_pyramid]
    size = (1280, 1280) if ltrb_pyramid == "p6" else SIZE
    from pycocotools.coco import COCO

    annotation = root / "annotations/instances_val2017.json"
    truth = COCO(str(annotation))
    categories = sorted(truth.getCatIds())
    images = sorted(truth.getImgIds())
    if len(images) != VAL_IMAGES or len(categories) != VAL_CLASSES:
        raise ValueError("Expected all 5000 COCO val2017 images and 80 classes")
    if backend == "onnx":
        predict = float_predictor(model, size, strides)
    else:
        from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
        predict = YOLO26Detect(YOLO26DetectConfig(model_path=str(model), platform=resolve_platform(backend),
                                                  input_shape=size, strides=list(strides), score_thres=SCORE, nms_thres=NMS))
    digest = hashlib.sha256()
    predictions = out / "predictions.json"
    count = 0
    with predictions.open("x") as stream:
        stream.write("[")
        for index, key in enumerate(images, 1):
            name = truth.imgs[key]["file_name"]
            data = (root / "val2017" / name).read_bytes()
            digest.update(name.encode() + hashlib.sha256(data).digest())
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(name)
            for row in coco_rows(key, categories, predict(frame)):
                if count:
                    stream.write(", ")
                json.dump(row, stream, allow_nan=False)
                count += 1
            if index % 100 == 0:
                print(f"{index}/5000", flush=True)
        stream.write("]")
    if not count:
        raise ValueError("Empty prediction set")
    receipt = dict(dataset="COCO val2017", images=len(images), dataset_sha256=digest.hexdigest(),
                   annotation_sha256=file_digest(annotation),
                   model_sha256=file_digest(model), backend=backend,
                   score_threshold=SCORE, nms_threshold=NMS)
    receipt.update(input_side=size[0], strides=list(strides), head="ltrb-" + ltrb_pyramid,
                   predictions_sha256=file_digest(predictions))
    if capture_only:
        (out / "capture.json").write_text(json.dumps(receipt, indent=2))
    else:
        score(truth, out, receipt)


def score_capture(root, out):
    from pycocotools.coco import COCO

    receipt = json.loads((out / "capture.json").read_text())
    annotation = root / "annotations/instances_val2017.json"
    if file_digest(annotation) != receipt["annotation_sha256"]:
        raise ValueError("COCO annotation digest mismatch")
    truth = COCO(str(annotation))
    ids = sorted(truth.getImgIds())
    if len(ids) != VAL_IMAGES or len(truth.getCatIds()) != VAL_CLASSES or receipt["images"] != len(ids):
        raise ValueError("Expected complete COCO val2017 capture")
    digest = hashlib.sha256()
    for key in ids:
        name = truth.imgs[key]["file_name"]
        digest.update(name.encode() + hashlib.sha256((root / "val2017" / name).read_bytes()).digest())
    if digest.hexdigest() != receipt["dataset_sha256"]:
        raise ValueError("Image digest mismatch")
    if file_digest(out / "predictions.json") != receipt["predictions_sha256"]:
        raise ValueError("Prediction digest mismatch")
    score(truth, out, receipt)


def score(truth, out, receipt):
    from pycocotools.cocoeval import COCOeval

    evaluator = COCOeval(truth, truth.loadRes(str(out / "predictions.json")), "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    receipt.update(box_ap=float(evaluator.stats[0]), ap50=float(evaluator.stats[1]),
                   ap75=float(evaluator.stats[2]))
    (out / "metrics.json").write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for mode in ("capture", "evaluate"):
        run = commands.add_parser(mode)
        run.add_argument("--root", required=True, type=Path)
        run.add_argument("--model", required=True, type=Path)
        run.add_argument("--backend", choices=("onnx", "x5", "s100", "s100p", "s600"), default="onnx")
        run.add_argument("--output-dir", required=True, type=Path)
        run.add_argument("--ltrb-pyramid", choices=PYRAMIDS, default="p5")
    scoring = commands.add_parser("score")
    scoring.add_argument("capture", type=Path)
    scoring.add_argument("--root", required=True, type=Path)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.command == "score":
        score_capture(args.root, args.capture)
    else:
        evaluate(args.model, args.root, args.backend, args.output_dir,
                 capture_only=args.command == "capture", ltrb_pyramid=args.ltrb_pyramid)
