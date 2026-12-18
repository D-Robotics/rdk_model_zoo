# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Paired COCO val2017 evaluation for YOLO26 one-to-one detectors and YOLOv5 v7."""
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


PYRAMIDS = {"tiny": (16, 32), "p5": (8, 16, 32), "p6": (8, 16, 32, 64)}


def float_predictor(model, size=SIZE, strides=PYRAMIDS["p5"], *, classes=80):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    image, = session.get_inputs()
    contract = LTRBDetectionContract(strides=strides, classes=classes)
    roles = {}
    for tensor in session.get_outputs():
        for stride in strides:
            for role, channels in (("cls", classes), ("box", 4)):
                if tensor.shape == [1, size[0] // stride, size[1] // stride, channels]:
                    roles[f"{role}_{stride}"] = tensor.name
    if len(roles) != 2 * len(strides) or len(session.get_outputs()) != len(roles):
        raise ValueError("Expected one NHWC logit and distance pair per stride")

    def predict(frame):
        canvas, geometry = resize_with_transform(frame, size)
        rgb = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        values = session.run(list(roles.values()), {image.name: rgb})
        boxes, scores, ids = decode_ltrb(dict(zip(roles, values)), contract, input_size=size,
                                         score_thres=SCORE, nms_thres=NMS)
        return inverse_boxes(boxes, geometry), scores, ids

    return predict


def evaluate(model, root, backend, out, *, v5_s=False, v5_p6=False, v3=None, ltrb_pyramid="p5"):
    strides = PYRAMIDS[ltrb_pyramid]
    size = (1280, 1280) if ltrb_pyramid == "p6" else SIZE
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    annotation = root / "annotations/instances_val2017.json"
    truth = COCO(str(annotation))
    categories = sorted(truth.getCatIds())
    images = sorted(truth.getImgIds())
    if len(images) != 5000 or len(categories) != 80:
        raise ValueError("Expected all 5000 COCO val2017 images and 80 classes")
    if v5_s or v5_p6 or v3:
        from samples.vision.yolov5.evaluator.v7_predictor import predictor
        predict = predictor(model, backend, SCORE, NMS, p6=v5_p6, v3=v3)
    elif backend == "onnx":
        predict = float_predictor(model, size, strides)
    else:
        from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
        predict = YOLO26Detect(YOLO26DetectConfig(model_path=str(model), platform=resolve_platform(backend),
                                                  input_shape=size, strides=list(strides), score_thres=SCORE, nms_thres=NMS))
    out.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()
    results = []
    for index, key in enumerate(images, 1):
        name = truth.imgs[key]["file_name"]
        data = (root / "val2017" / name).read_bytes()
        digest.update(name.encode() + hashlib.sha256(data).digest())
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(name)
        boxes, scores, labels = predict(frame)
        for box, score, label in zip(boxes, scores, labels):
            x, y, right, bottom = map(float, box)
            results.append(dict(image_id=key, category_id=categories[int(label)],
                                bbox=[x, y, right - x, bottom - y], score=float(score)))
        if index % 100 == 0:
            print(f"{index}/5000", flush=True)
    if not results:
        raise ValueError("Empty prediction set")
    predictions = out / "predictions.json"
    with predictions.open("w") as stream:
        json.dump(results, stream, allow_nan=False)
    evaluator = COCOeval(truth, truth.loadRes(str(predictions)), "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    receipt = dict(dataset="COCO val2017", images=len(images), dataset_sha256=digest.hexdigest(),
                   annotation_sha256=hashlib.sha256(annotation.read_bytes()).hexdigest(),
                   model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(), backend=backend,
                   score_threshold=SCORE, nms_threshold=NMS, box_ap=float(evaluator.stats[0]),
                   ap50=float(evaluator.stats[1]), ap75=float(evaluator.stats[2]))
    if v5_s or v5_p6 or v3:
        receipt.update(head="yolov5-v7-raw-f32", resize="stretch-nearest", max_det=100, classwise=True)
    if v3:
        receipt.update(head="yolov3-v7-raw-f32", variant=v3, input_side=640,
                       strides=[16, 32] if v3 == "tiny" else [8, 16, 32])
    if ltrb_pyramid != "p5":
        receipt.update(input_side=size[0], strides=list(strides), head="ltrb-" + ltrb_pyramid)
    if v5_p6:
        receipt.update(input_side=1280, strides=[8, 16, 32, 64])
    (out / "metrics.json").write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", choices=("onnx", "x5", "s100", "s100p", "s600"), default="onnx")
    parser.add_argument("--output-dir", required=True, type=Path)
    heads = parser.add_mutually_exclusive_group()
    heads.add_argument("--v3", choices=("base", "spp", "tiny"), help="YOLOv3 v7 raw heads")
    heads.add_argument("--ltrb-pyramid", choices=PYRAMIDS, default="p5")
    heads.add_argument("--v5-p6", action="store_true", help="YOLOv5 v7 P6 raw F32 at 1280")
    heads.add_argument("--v5-s", action="store_true", help="YOLOv5 v7 S-series raw-F32 class-wise NMS")
    args = parser.parse_args()
    evaluate(args.model, args.root, args.backend, args.output_dir, v5_s=args.v5_s, v5_p6=args.v5_p6,
             v3=args.v3, ltrb_pyramid=args.ltrb_pyramid)
