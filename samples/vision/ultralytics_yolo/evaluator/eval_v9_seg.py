# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate closed-set YOLOv9 segmentation on COCO val2017."""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.evaluator.coco_segmentation import (
    capture_predictions, load_truth, score_records, verified_capture,
)
from samples.vision.ultralytics_yolo.evaluator.eval_common import capture_directory, file_digest
from samples.vision.ultralytics_yolo.evaluator.ltrb_predictor import NMS, predictor

CONF = 0.001


def ordered_categories(truth, manifest):
    categories = sorted(truth.getCatIds())
    if len(categories) != 80 or manifest["labels"] != [truth.cats[i]["name"] for i in categories]:
        raise ValueError("Label order must exactly match COCO's 80 categories")
    return categories


def evaluate(args):
    """Prepare a writable staging directory before loading a model."""
    with capture_directory(args.output) as stage:
        capture(argparse.Namespace(**{**vars(args), "output": stage}))


def capture(args):
    truth = load_truth(args.root / "annotations/instances_val2017.json", args.capture_only)
    manifest = json.loads(args.manifest.read_text())
    closed = manifest["mode"] == "closed-set"
    if not closed or manifest["variant"] not in {"yolov9c-seg", "yolov9e-seg"}:
        raise ValueError("Unexpected closed-set segmentation variant")
    ordered_categories(truth, manifest)
    variant = manifest["variant"]

    def make_predictor(options):
        return predictor(options, classes=80, conf=CONF)

    records, scores = capture_predictions(
        args, truth, manifest, variant, make_predictor, conf=CONF, nms=NMS, pad=127)
    if not args.capture_only:
        score_records(truth, records, scores)


def score_capture(directory, root):
    truth, records, scores = verified_capture(directory, root, conf=CONF, nms=NMS, pad=127)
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
    run.add_argument("--roles", type=Path)
    run.set_defaults(size=640)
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
