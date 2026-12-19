# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate YOLOv5 v7.0 instance segmentation on COCO val2017."""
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
from samples.vision.yolov5.runtime.python.segmentation import decode, letterbox, ANCHORS
from samples.vision.yolov5.conversion.export_v7_seg import CHECKPOINTS, COMMIT

CONF, NMS = .001, .6


def predictor(args):
    if args.backend == "onnx":
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(args.model), opts, providers=["CPUExecutionProvider"])
        image, = session.get_inputs()
        if image.shape != [1, 3, 640, 640] or image.type != "tensor(float)":
            raise ValueError("Expected float RGB input at 640x640")
        names = [v.name for v in session.get_outputs()]

        def forward(bgr):
            rgb = np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
            return dict(zip(names, session.run(names, {image.name: rgb})))
    else:
        from samples.vision.ultralytics_yolo.runtime.python.backend import RuntimeMetadata, bind_nv12_inputs
        from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
        from utils.py_utils.image import bgr_to_nv12_planes
        from utils.py_utils.runtime import RuntimeSession
        session = RuntimeSession(args.model, target=args.backend)
        session.load()
        if len(getattr(session.runtime, "model_names", ()) or ()) != 1:
            raise ValueError("Expected a standalone model")
        meta = RuntimeMetadata.from_runtime(session.runtime)
        binding = bind_nv12_inputs(resolve_platform(args.backend), meta.model_name, meta.input_names,
                                   meta.input_shapes, meta.input_dtypes, input_shape_override=(640, 640))

        def forward(bgr):
            return session.run(binding.build(*bgr_to_nv12_planes(bgr)))[meta.model_name]

    def predict(frame):
        canvas, geometry = letterbox(frame)
        return decode(forward(canvas), geometry, CONF, NMS)
    return predict


def evaluate(args):
    from pycocotools.coco import COCO

    annotation = args.root / "annotations/instances_val2017.json"
    truth = COCO(str(annotation))
    manifest = json.loads(args.manifest.read_text())
    variants = {sha: Path(name).stem for name, sha in CHECKPOINTS.items()}
    variant = variants[manifest["checkpoint_sha256"]]
    categories = sorted(truth.getCatIds())
    if (manifest["source_commit"] != COMMIT or len(categories) != 80
            or not np.array_equal(np.asarray(manifest["anchors"]).flatten(), ANCHORS)):
        raise ValueError("Invalid v7.0 COCO segmentation contract")
    ids = sorted(truth.getImgIds())
    if len(ids) != 5000:
        raise ValueError("Expected the full 5000-image COCO val2017 split")
    model_sha = hashlib.sha256(args.model.read_bytes()).hexdigest()
    if args.backend == "onnx" and manifest["onnx_sha256"] != model_sha:
        raise ValueError("Segmentation manifest and ONNX differ")
    predict = predictor(args)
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
    scores.update(variant=variant, checkpoint_sha256=manifest["checkpoint_sha256"],
                  onnx_sha256=manifest["onnx_sha256"], max_det=300, pad=114)
    scores["records_sha256"] = file_digest(records)
    (args.output / "capture.json").write_text(json.dumps(scores, indent=2))
    if not args.capture_only:
        score_records(truth, records, scores)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_capture(directory, root):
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
    parser.add_argument("--backend", required=True, choices=("onnx", "x5", "s100", "s100p", "s600"))
    evaluate(parser.parse_args())
