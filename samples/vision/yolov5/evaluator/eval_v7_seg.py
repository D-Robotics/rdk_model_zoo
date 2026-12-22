# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate YOLOv5 v7.0 instance segmentation on COCO val2017."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.evaluator.coco_segmentation import (
    capture_predictions, load_truth, score_records, verified_capture,
)
from samples.vision.ultralytics_yolo.evaluator.eval_common import capture_directory, file_digest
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
        from samples.vision.yolov5.runtime.python.segmentation import YOLOv5Segmentation
        model = YOLOv5Segmentation(args.model, target=args.backend,
                                  score_thres=CONF, nms_thres=NMS, max_det=300)
        return model.predict

    def predict(frame):
        canvas, geometry = letterbox(frame)
        return decode(forward(canvas), geometry, CONF, NMS, max_det=300)
    return predict


def evaluate(args):
    """Prepare a writable staging directory before loading a model."""
    with capture_directory(args.output) as stage:
        capture(argparse.Namespace(**{**vars(args), "output": stage}))


def capture(args):
    truth = load_truth(args.root / "annotations/instances_val2017.json", args.capture_only)
    manifest = json.loads(args.manifest.read_text())
    variants = {sha: Path(name).stem for name, sha in CHECKPOINTS.items()}
    variant = variants.get(manifest["checkpoint_sha256"])
    categories = sorted(truth.getCatIds())
    if (not variant or manifest["source_commit"] != COMMIT or len(categories) != 80
            or not np.array_equal(np.asarray(manifest["anchors"]).flatten(), ANCHORS)):
        raise ValueError("Invalid v7.0 COCO segmentation contract")
    records, scores = capture_predictions(
        args, truth, manifest, variant, predictor, conf=CONF, nms=NMS, pad=114)
    if not args.capture_only:
        score_records(truth, records, scores)


def score_capture(directory, root):
    truth, records, scores = verified_capture(directory, root, conf=CONF, nms=NMS, pad=114)
    score_records(truth, records, scores)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("capture", help="Run inference on full COCO val2017")
    run.add_argument("--root", required=True, type=Path)
    run.add_argument("--capture-only", action="store_true", help="Save predictions for host scoring")
    run.add_argument("--manifest", required=True, type=Path)
    run.add_argument("--model", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--backend", required=True, choices=("onnx", "x5", "s100", "s100p", "s600"))
    score = commands.add_parser("score", help="Score a completed capture using bounded memory")
    score.add_argument("capture", type=Path)
    score.add_argument("--root", required=True, type=Path)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "score":
        score_capture(args.capture, args.root)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
