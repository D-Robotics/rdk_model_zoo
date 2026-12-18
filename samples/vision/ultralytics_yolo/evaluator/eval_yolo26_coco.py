# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Paired COCO val2017 evaluation for YOLO26 one-to-one detectors and split RT-DETR."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.runtime.python.backend import LTRBDetectionContract
from samples.vision.ultralytics_yolo.runtime.python.detect import (
    YOLO26Detect, YOLO26DetectConfig, decode_ltrb, inverse_boxes, resize_with_transform,
)

SIZE = (640, 640)
SCORE = 0.001
NMS = 0.70


def float_predictor(model):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    image, = session.get_inputs()
    contract = LTRBDetectionContract()
    roles = {}
    for tensor in session.get_outputs():
        for stride in (8, 16, 32):
            for role, channels in (("cls", 80), ("box", 4)):
                if tensor.shape == [1, 640 // stride, 640 // stride, channels]:
                    roles[f"{role}_{stride}"] = tensor.name
    if len(roles) != 6 or len(session.get_outputs()) != 6:
        raise ValueError("Expected six 640-square YOLO26 one-to-one NHWC outputs")

    def predict(frame):
        canvas, geometry = resize_with_transform(frame, SIZE)
        rgb = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        values = session.run(list(roles.values()), {image.name: rgb})
        boxes, scores, ids = decode_ltrb(dict(zip(roles, values)), contract, input_size=SIZE,
                                         score_thres=SCORE, nms_thres=NMS)
        return inverse_boxes(boxes, geometry), scores, ids

    return predict


def evaluate(model, root, backend, out, decoder=None, *, capture_only=False):
    from pycocotools.coco import COCO

    annotation = root / "annotations/instances_val2017.json"
    truth = COCO(str(annotation))
    categories = sorted(truth.getCatIds())
    images = sorted(truth.getImgIds())
    if len(images) != 5000 or len(categories) != 80:
        raise ValueError("Expected all 5000 COCO val2017 images and 80 classes")
    if decoder is not None:
        from samples.vision.ultralytics_yolo.runtime.python.rtdetr import predictor
        predict = predictor(model, decoder, backend, SCORE)
    elif backend == "onnx":
        predict = float_predictor(model)
    else:
        from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
        predict = YOLO26Detect(YOLO26DetectConfig(model_path=str(model), platform=resolve_platform(backend),
                                                  input_shape=SIZE, score_thres=SCORE, nms_thres=NMS))
    out.mkdir(parents=True, exist_ok=False)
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
            boxes, scores, labels = predict(frame)
            for box, confidence, label in zip(boxes, scores, labels):
                x, y, right, bottom = map(float, box)
                if count:
                    stream.write(", ")
                count += 1
                json.dump(dict(image_id=key, category_id=categories[int(label)],
                               bbox=[x, y, right - x, bottom - y], score=float(confidence)), stream, allow_nan=False)
            if index % 100 == 0:
                print(f"{index}/5000", flush=True)
        stream.write("]")
    if not count:
        raise ValueError("Empty prediction set")
    receipt = dict(dataset="COCO val2017", images=len(images), dataset_sha256=digest.hexdigest(),
                   annotation_sha256=hashlib.sha256(annotation.read_bytes()).hexdigest(),
                   model_sha256=file_digest(model), backend=backend,
                   score_threshold=SCORE, nms_threshold=NMS)
    if decoder is not None:
        receipt.pop("nms_threshold")
        receipt.update(decoder_sha256=hashlib.sha256(decoder.read_bytes()).hexdigest(),
                       decoder_backend="onnxruntime-cpu", query_class_topk=300, resize="stretch")
    if capture_only:
        receipt["predictions_sha256"] = file_digest(predictions)
        (out / "capture.json").write_text(json.dumps(receipt, indent=2))
    else:
        score(truth, out, receipt)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def score_capture(root, out):
    from pycocotools.coco import COCO

    receipt = json.loads((out / "capture.json").read_text())
    annotation = root / "annotations/instances_val2017.json"
    if file_digest(annotation) != receipt["annotation_sha256"]:
        raise ValueError("COCO annotation digest mismatch")
    truth = COCO(str(annotation))
    ids = sorted(truth.getImgIds())
    if len(ids) != 5000 or len(truth.getCatIds()) != 80 or receipt["images"] != len(ids):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    if sys.argv[1:2] == ["score"]:
        parser.add_argument("command", choices=["score"])
        parser.add_argument("capture", type=Path)
        args = parser.parse_args()
        score_capture(args.root, args.capture)
        sys.exit(0)
    parser.add_argument("--capture-only", action="store_true")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", choices=("onnx", "x5", "s100", "s100p", "s600"), default="onnx")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--rtdetr-decoder", type=Path, help="RT-DETR decoder ONNX paired with --model encoder")
    args = parser.parse_args()
    evaluate(args.model, args.root, args.backend, args.output_dir, args.rtdetr_decoder,
             capture_only=args.capture_only)
