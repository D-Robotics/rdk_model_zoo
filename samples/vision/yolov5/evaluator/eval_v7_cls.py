# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Full YOLOv5 v7.0 classification evaluation on ImageNetV2 MatchedFrequency."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from samples.vision.ultralytics_yolo.runtime.python.classify import YoloCls, YoloClsConfig, classification_topk
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform


def records(manifest):
    rows = manifest["images"]
    if (manifest["dataset"] != "ImageNetV2 MatchedFrequency" or manifest["split"] != "test"
            or len(rows) != 10000 or len({r["path"] for r in rows}) != 10000
            or Counter(r["label_id"] for r in rows) != Counter({i: 10 for i in range(1000)})):
        raise ValueError("Require exactly ten distinct records for each of 1000 classes")
    for row in rows:
        p = Path(row["path"])
        if len(p.parts) != 2 or p.parts[0] != str(row["label_id"]) or p.suffix != ".jpeg":
            raise ValueError("Expected a numeric class folder and a JPEG filename")
    return sorted(rows, key=lambda r: r["path"])


def center_crop(frame):
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("Expected uint8 BGR image")
    h, w = frame.shape[:2]
    side = min(h, w)
    y, x = (h - side) // 2, (w - side) // 2
    return cv2.resize(frame[y:y+side, x:x+side], (224, 224), interpolation=cv2.INTER_LINEAR)


def predictor(model, backend):
    if backend != "onnx":
        return YoloCls(YoloClsConfig(str(model), platform=resolve_platform(backend),
                                     input_shape=(224, 224), topk=5, resize_type=0)).predict
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    image, = session.get_inputs()
    if image.type != "tensor(float)" or image.shape != [1, 3, 224, 224]:
        raise ValueError("Expected static 224 RGB classification graph")

    def predict(crop):
        tensor = np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
        logits, = session.run(None, {image.name: tensor})
        if logits.shape != (1, 1000):
            raise ValueError("Expected 1000 logits")
        return classification_topk(logits, 5)
    return predict


def evaluate(root, model, output, backend):
    manifest = json.loads((root / "manifest.json").read_text())
    rows = records(manifest)
    predict = predictor(model, backend)
    digest = hashlib.sha256()
    total = np.zeros(2, dtype=np.int64)
    for index, row in enumerate(rows, 1):
        data = (root / "images" / row["path"]).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if sha != row["sha256"]:
            raise ValueError("JPEG digest mismatch: " + row["path"])
        digest.update((row["path"] + " " + sha + "\n").encode())
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        ids = [int(i) for i, _ in predict(center_crop(frame))]
        if len(ids) != 5 or len(set(ids)) != 5 or min(ids) < 0 or max(ids) >= 1000:
            raise ValueError("Invalid class indices")
        total += (row["label_id"] == ids[0], row["label_id"] in ids)
        if index % 500 == 0:
            print(index, "/ 10000", flush=True)
    result = dict(dataset=manifest["dataset"], split="test", images=len(rows), backend=backend,
                  dataset_sha256=digest.hexdigest(), model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                  preprocess="center-square-linear-224", top1=float(total[0]/len(rows)), top5=float(total[1]/len(rows)))
    with output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--backend", required=True, choices=("onnx", "x5", "s100", "s100p", "s600"))
    evaluate(**vars(parser.parse_args()))
