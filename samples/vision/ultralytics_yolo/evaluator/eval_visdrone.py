# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""VisDrone2019 DET validation with Ultralytics label filtering and COCO bbox AP."""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.evaluator.eval_yolo26_coco import NMS, SCORE, float_predictor
from samples.vision.ultralytics_yolo.runtime.python.detect import YOLO26Detect, YOLO26DetectConfig

ARCHIVE = "abeea063037e5d20398837deb11084e652402a34ddf4f207bdf541a6f2a35ef9"
PREFIX = "VisDrone2019-DET-val/"
LABELS = ("pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
          "awning-tricycle", "bus", "motor")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def annotations(text):
    for row in text.strip().splitlines():
        x, y, w, h, valid, category, _, _ = map(int, row.split(","))
        if valid == 0:
            continue
        if valid != 1 or not 1 <= category <= len(LABELS) or min(w, h) <= 0:
            raise ValueError("Invalid VisDrone box")
        yield category, [x, y, w, h]


def evaluate(model, archive, backend, output):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    if digest(archive) != ARCHIVE:
        raise ValueError("Expected original VisDrone2019-DET-val.zip")
    if backend == "onnx":
        predict = float_predictor(model, classes=len(LABELS))
    else:
        from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
        predict = YOLO26Detect(YOLO26DetectConfig(
            model_path=str(model), platform=resolve_platform(backend), classes_num=len(LABELS),
            input_shape=(640, 640), score_thres=SCORE, nms_thres=NMS))
    output.mkdir(parents=True, exist_ok=False)
    truth = COCO()
    images, objects, predictions = [], [], []
    with zipfile.ZipFile(archive) as data:
        names = sorted(n for n in data.namelist() if n.startswith(PREFIX + "images/") and n.endswith(".jpg"))
        if len(set(names)) != 548 or len(names) != 548:
            raise ValueError("Expected all 548 images")
        for key, name in enumerate(names, 1):
            frame = cv2.imdecode(np.frombuffer(data.read(name), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(name)
            images.append(dict(id=key, file_name=name, height=frame.shape[0], width=frame.shape[1]))
            text = data.read(PREFIX + "annotations/" + Path(name).stem + ".txt").decode()
            for category, box in annotations(text):
                objects.append(dict(id=len(objects) + 1, image_id=key, category_id=category,
                                    bbox=box, area=box[2] * box[3], iscrowd=0))
            boxes, scores, labels = predict(frame)
            if not len(boxes) == len(scores) == len(labels):
                raise ValueError("Inconsistent prediction lengths")
            for box, score, label in zip(boxes, scores, labels):
                x, y, right, bottom = map(float, box)
                if not 0 <= label < len(LABELS) or not 0 <= score <= 1 or right < x or bottom < y:
                    raise ValueError("Invalid detector prediction")
                predictions.append(dict(image_id=key, category_id=int(label) + 1,
                                        bbox=[x, y, right - x, bottom - y], score=float(score)))
            if key % 50 == 0:
                print(f"{key}/548", flush=True)
    if len(objects) != 38759 or not predictions:
        raise ValueError("Unexpected annotation count or empty predictions")
    truth.dataset = dict(info={}, images=images, annotations=objects,
                         categories=[dict(id=i, name=n) for i, n in enumerate(LABELS, 1)])
    truth.createIndex()
    path = output / "predictions.json"
    with path.open("x") as stream:
        json.dump(predictions, stream, allow_nan=False)
    evaluator = COCOeval(truth, truth.loadRes(predictions), "bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    metrics = dict(dataset="VisDrone2019-DET-val", dataset_sha256=ARCHIVE, images=len(images),
                   objects=len(objects), protocol="valid-rows-coco-bbox", max_det=100,
                   backend=backend, model_sha256=digest(model), predictions_sha256=digest(path),
                   score_threshold=SCORE, nms_threshold=NMS, box_ap=float(evaluator.stats[0]),
                   ap50=float(evaluator.stats[1]), ap75=float(evaluator.stats[2]))
    (output / "metrics.json").write_text(json.dumps(metrics, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "archive", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--backend", choices=("onnx", "x5", "s100", "s100p", "s600"), default="onnx")
    evaluate(**vars(parser.parse_args()))
