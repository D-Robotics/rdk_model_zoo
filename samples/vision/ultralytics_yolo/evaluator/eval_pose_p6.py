# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate the four-scale DFL pose graph on all COCO val2017 images."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.runtime.python.backend import DFLPoseContract
from samples.vision.ultralytics_yolo.runtime.python.detect import resize_with_transform
from samples.vision.ultralytics_yolo.runtime.python.pose import YoloPose, YoloPoseConfig, decode_pose

SIZE = (1280, 1280)
STRIDES = (8, 16, 32, 64)
SCORE = 0.001
NMS = 0.7


def predictor(path, backend):
    if backend != "onnx":
        from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
        return YoloPose(YoloPoseConfig(str(path), input_shape=SIZE, platform=resolve_platform(backend),
                                      strides=list(STRIDES), score_thres=SCORE, nms_thres=NMS)).predict
    import onnxruntime as ort

    config = ort.SessionOptions()
    config.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), config, providers=["CPUExecutionProvider"])
    contract = DFLPoseContract(strides=STRIDES)
    names = list(contract.required_roles)
    image, = session.get_inputs()
    if image.shape != [1, 3, 1280, 1280] or {x.name for x in session.get_outputs()} != set(names):
        raise ValueError("Expected the 1280-pixel Pose-P6 graph with twelve raw outputs")

    def predict(frame):
        canvas, geometry = resize_with_transform(frame, SIZE)
        data = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        outputs = dict(zip(names, session.run(names, {image.name: data})))
        return decode_pose(outputs, contract, geometry, SCORE, NMS)
    return predict


def evaluate(args):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    annotation = args.root / "annotations/person_keypoints_val2017.json"
    truth = COCO(str(annotation))
    ids = sorted(truth.getImgIds())
    if len(ids) != 5000 or truth.getCatIds() != [1] or len(truth.cats[1]["keypoints"]) != 17:
        raise ValueError("Expected the full COCO val2017 person keypoint annotations")
    predict = predictor(args.model, args.backend)
    args.output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256(annotation.read_bytes())
    records = []
    for index, key in enumerate(ids, 1):
        name = truth.imgs[key]["file_name"]
        data = (args.root / "val2017" / name).read_bytes()
        digest.update(name.encode() + hashlib.sha256(data).digest())
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(name)
        boxes, scores, _, points, visibility = predict(frame)
        # COCO keypoint evaluation uses a maximum of 20 detections per image.
        for i in np.argsort(-scores, kind="stable")[:20]:
            x, y, r, b = map(float, boxes[i])
            kpts = np.column_stack((points[i], visibility[i].reshape(17) > 0))
            records.append(dict(image_id=key, category_id=1, score=float(scores[i]),
                                bbox=[x, y, r - x, b - y], keypoints=kpts.flatten().tolist()))
        if index % 100 == 0:
            print(f"{index}/5000", flush=True)
    with (args.output / "predictions.json").open("x") as stream:
        json.dump(records, stream, allow_nan=False)
    evaluator = COCOeval(truth, truth.loadRes(records), "keypoints")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    result = dict(dataset="COCO val2017 keypoints", images=len(ids), dataset_sha256=digest.hexdigest(),
                  backend=args.backend, model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                  score_threshold=SCORE, nms_threshold=NMS, max_det=20, strides=STRIDES,
                  keypoint_ap=float(evaluator.stats[0]), ap50=float(evaluator.stats[1]),
                  ap75=float(evaluator.stats[2]))
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=("onnx", "x5", "s100", "s100p", "s600"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    evaluate(parser.parse_args())
