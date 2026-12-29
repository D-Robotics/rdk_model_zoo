# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Capture a complete rotated validation split, then score on a host with Ultralytics."""

import argparse
import hashlib
import json
import math
import sys
from itertools import zip_longest
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_yolo.evaluator.eval_common import capture_directory, file_digest
from samples.vision.ultralytics_yolo.runtime.python.backend import LTRBOBBContract
from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
from samples.vision.ultralytics_yolo.runtime.python.detect import resize_with_transform
from samples.vision.ultralytics_yolo.runtime.python.obb import YOLO26OBB, YOLO26OBBConfig, decode_obb

SPLITS = {
    "dota": (1024, 15, (("images/val", "labels/val", 458),)),
    "scene-text": (640, 1, (("coco-text/val/images", "coco-text/val/labels", 4927),
                            ("hiertext/val/images", "hiertext/val/labels", 1724))),
}
CONF, NMS = 0.01, 0.70


def pairs(root, dataset):
    items = []
    for images, labels, count in SPLITS[dataset][2]:
        paths = sorted((root / images).glob("*.jpg"))
        if len(paths) != count:
            raise ValueError(f"{images} requires {count} images, found {len(paths)}")
        for path in paths:
            label = root / labels / (path.stem + ".txt")
            if not label.is_file():
                raise FileNotFoundError(label)
            items.append((path, label))
    return items


def ground_truth(data, width, height, classes, *, dota=False):
    # DOTA-v1 val includes edge polygons up to 1.00264. Retain their geometry
    # within the 1% annotation tolerance used by Ultralytics verify_image_label.
    tolerance = 0.01 if dota else 0.0
    rows = []
    for line in data.decode().splitlines():
        if not line.strip():
            continue
        label, *coords = line.split()
        cid = int(label)
        if not 0 <= cid < classes or len(coords) < 6 or len(coords) % 2:
            raise ValueError("Invalid polygon class or coordinate count")
        poly = np.array(coords, dtype=np.float32).reshape(-1, 2)
        if not np.isfinite(poly).all() or np.any(poly < -tolerance) or np.any(poly > 1 + tolerance):
            raise ValueError("Expected normalized polygon coordinates")
        poly *= (width, height)
        (x, y), (w, h), degrees = cv2.minAreaRect(poly)
        if w > 0 and h > 0:
            rows.append([cid, x, y, w, h, math.radians(degrees)])
    return rows


def predictor(model, dataset, target, backend, roles=None, classwise_nms=False):
    size, classes, _ = SPLITS[dataset]
    profile = resolve_platform(target)
    if classwise_nms and (profile.family != "s" or dataset != "dota"):
        raise ValueError("--classwise-nms is only for S-series DOTA diagnostics")
    default = LTRBOBBContract(classes=classes)
    names = None
    if roles is not None:
        names = roles
        if (not isinstance(names, dict) or set(names) != set(default.required_roles)
                or not all(isinstance(name, str) and name.strip() for name in names.values())
                or len(set(names.values())) != len(names)):
            raise ValueError("Expected one distinct tensor name per class, box and angle output")
    elif backend != "board":
        names = {key: key for key in default.required_roles}
    contract = LTRBOBBContract(classes=classes, output_roles=names)
    if backend == "board":
        return YOLO26OBB(YOLO26OBBConfig(str(model), platform=profile, classes_num=classes,
                                         input_shape=(size, size), contract=contract,
                                         score_thres=CONF, nms_thres=NMS,
                                         classwise_nms=classwise_nms)).predict
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    image, = session.get_inputs()
    if image.shape != [1, 3, size, size]:
        raise ValueError("Expected a static NCHW image input")
    if set(names.values()) != {out.name for out in session.get_outputs()}:
        raise ValueError("Tensor names differ from the exported OBB contract")

    def predict(frame):
        canvas, transform = resize_with_transform(frame, (size, size))
        rgb = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        outputs = session.run(list(names.values()), {image.name: rgb})
        return decode_obb(dict(zip(names, outputs)), contract, transform, CONF, NMS,
                          platform_family=profile.family, classwise_nms=classwise_nms)

    return predict


def capture(args):
    with capture_directory(args.output) as stage:
        _capture(args, stage)


def _capture(args, stage):
    items = pairs(args.root, args.dataset)
    roles = json.loads(args.roles.read_text()) if args.roles else None
    classwise = getattr(args, "classwise_nms", False)
    predict = predictor(args.model, args.dataset, args.target, args.backend, roles, classwise)
    size, classes, _ = SPLITS[args.dataset]
    digest = hashlib.sha256()
    records = stage / "records.jsonl"
    with records.open("w") as stream:
        for index, (path, label) in enumerate(items, 1):
            image, data = path.read_bytes(), label.read_bytes()
            name = path.relative_to(args.root).as_posix()
            digest.update(name.encode() + b"\0" + hashlib.sha256(image).digest() + hashlib.sha256(data).digest())
            frame = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(name)
            height, width = frame.shape[:2]
            truth = ground_truth(data, width, height, classes, dota=args.dataset == "dota")
            predictions = sorted(predict(frame), key=lambda row: -row["score"])[:300]
            rows = [[p["id"], p["score"], *p["rrect"]] for p in predictions]
            stream.write(json.dumps(dict(image=name, truth=truth, predictions=rows), allow_nan=False) + "\n")
            if index % 100 == 0:
                print(f"{index}/{len(items)}", flush=True)
    meta = dict(images=len(items), dataset=args.dataset, target=args.target, backend=args.backend,
                size=size, conf=CONF, nms=NMS, max_det=300, dataset_sha256=digest.hexdigest(),
                model_sha256=file_digest(args.model), roles=roles,
                records_sha256=file_digest(records))
    if classwise:
        meta["classwise_nms"] = True
    (stage / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")


def scoring_rows(records, meta, reference=None):
    """Optionally pair board detections with host annotations in capture order."""
    if reference is None:
        with records.open() as stream:
            yield from map(json.loads, stream)
        return

    ref = json.loads((reference / "capture.json").read_text())
    if meta["backend"] != "board" or ref["backend"] != "onnx":
        raise ValueError("Expected a board capture and an ONNX reference")
    for key in ("dataset", "dataset_sha256", "images", "size", "target", "conf", "nms", "max_det"):
        if meta[key] != ref[key]:
            raise ValueError(f"Reference mismatch for {key}")
    if meta.get("classwise_nms", False) != ref.get("classwise_nms", False):
        raise ValueError("Reference mismatch for classwise_nms")
    source = reference / "records.jsonl"
    if file_digest(source) != ref["records_sha256"]:
        raise ValueError("Reference records digest mismatch")
    meta.update(reference_records_sha256=ref["records_sha256"], reference_model_sha256=ref["model_sha256"])
    with records.open() as board, source.open() as host:
        for item, expected in zip_longest(map(json.loads, board), map(json.loads, host)):
            if item is None or expected is None or item["image"] != expected["image"]:
                raise ValueError("Reference image order or count mismatch")
            if [r[0] for r in item["truth"]] != [r[0] for r in expected["truth"]]:
                raise ValueError(f"Reference class sequence mismatch for {item['image']}")
            yield dict(item, truth=expected["truth"])


def score(directory, reference=None):
    meta = json.loads((directory / "capture.json").read_text())
    records = directory / "records.jsonl"
    size, classes, splits = SPLITS[meta["dataset"]]
    if meta["records_sha256"] != file_digest(records) or meta["size"] != size:
        raise ValueError("Capture data or input size mismatch")
    import torch
    import ultralytics
    from ultralytics.engine.validator import BaseValidator
    from ultralytics.utils.metrics import ap_per_class, batch_probiou

    validator = SimpleNamespace(iouv=torch.linspace(0.5, 0.95, 10), niou=10)
    seen = set()
    stats = []
    for item in scoring_rows(records, meta, reference):
        if item["image"] in seen:
            raise ValueError("Duplicate image")
        seen.add(item["image"])
        gt = torch.tensor(item["truth"], dtype=torch.float32).reshape(-1, 6)
        det = torch.tensor(item["predictions"], dtype=torch.float32).reshape(-1, 7)
        correct = torch.zeros((len(det), 10), dtype=torch.bool)
        if len(gt) and len(det):
            overlaps = batch_probiou(gt[:, 1:], det[:, 2:])
            correct = BaseValidator.match_predictions(validator, det[:, 0], gt[:, 0], overlaps)
        stats.append((correct.numpy(), det[:, 1].numpy(), det[:, 0].numpy(), gt[:, 0].numpy()))
    if len(seen) != meta["images"] or any(
        sum(name.startswith(prefix + "/") for name in seen) != count for prefix, _, count in splits
    ):
        raise ValueError("Incomplete split")
    tp, conf, pred, truth = (np.concatenate(items) for items in zip(*stats))
    if len(conf) == 0 or len(np.unique(truth)) != classes:
        raise ValueError("Empty predictions or missing ground truth classes")
    ap, ids = ap_per_class(tp, conf, pred, truth)[5:7]
    meta.update(map_50=float(ap[:, 0].mean()), map_50_95=float(ap.mean()),
                per_class_ap50=dict(zip(map(str, ids), ap[:, 0].tolist())),
                metric="Ultralytics OBB ProbIoU", ultralytics_version=ultralytics.__version__)
    payload = json.dumps(meta, indent=2, allow_nan=False)
    output = "metrics-reference.json" if reference is not None else "metrics.json"
    (directory / output).write_text(payload + "\n")
    print(payload)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("capture")
    run.add_argument("--root", type=Path, required=True)
    run.add_argument("--dataset", choices=SPLITS, required=True)
    run.add_argument("--target", choices=("x5", "s100", "s100p", "s600"), required=True)
    run.add_argument("--backend", choices=("board", "onnx"), required=True)
    run.add_argument("--classwise-nms", action="store_true", help="Run OpenCV NMS per class for S-series DOTA")
    run.add_argument("--roles", type=Path, help="Explicit role-to-tensor JSON for renamed compiler outputs")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    scoring = commands.add_parser("score")
    scoring.add_argument("directory", type=Path)
    scoring.add_argument("--reference", type=Path, help="Use labels from the matching host ONNX capture")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.command == "capture":
        capture(args)
    else:
        score(args.directory, args.reference)
