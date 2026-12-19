# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate one ground-truth box per non-crowd COCO val2017 instance."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.ultralytics_sam.runtime.python.pipeline import BoxPipeline, sha

ANNOTATION = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"


def index(root):
    from pycocotools.coco import COCO
    path = root / "annotations/instances_val2017.json"
    if sha(path) != ANNOTATION:
        raise ValueError("Expected COCO val2017 instances annotation")
    coco = COCO(str(path))
    images = sorted(coco.getImgIds())
    if len(images) != 5000:
        raise ValueError("Expected 5000 images")
    return coco, images


def overlap(pred, truth):
    if pred.shape != truth.shape or pred.dtype != np.bool_:
        raise ValueError("Invalid predicted mask")
    common = int(np.count_nonzero(pred & truth))
    union = int(np.count_nonzero(pred | truth))
    if not union:
        raise ValueError("Empty mask union")
    return common, union


def evaluate(model, root, output, start=0, count=5000, target="onnx", compiled=None):
    if start < 0 or count <= 0 or start + count > 5000:
        raise ValueError("Invalid range")
    cv2.setNumThreads(1)
    coco, images = index(root)
    pipe = BoxPipeline(model, target=target, compiled=compiled)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{start:04}-{count:04}.jsonl"
    tmp = path.with_suffix(".partial")
    if path.exists():
        raise FileExistsError(path)
    with tmp.open("x") as stream:
        for offset, key in enumerate(images[start:start + count], start + 1):
            info = coco.imgs[key]
            data = (root / "val2017" / info["file_name"]).read_bytes()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape[:2] != (info["height"], info["width"]):
                raise ValueError(info["file_name"])
            rows = []
            ids = sorted(coco.getAnnIds(imgIds=[key], iscrowd=False))
            if ids:
                encoded = pipe.encode(image)
                for aid in ids:
                    obj = coco.anns[aid]
                    x, y, w, h = obj["bbox"]
                    mask, quality, token = pipe.decode(encoded, [x, y, x + w, y + h])
                    common, union = overlap(mask, coco.annToMask(obj).astype(bool))
                    rows.append([aid, common, union, token, quality])
            record = dict(image=key, sha256=hashlib.sha256(data).hexdigest(), instances=rows,
                          encoder=pipe.digest, backend=target, decoder=pipe.metadata["decoder_sha256"])
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            if offset % 25 == 0:
                print(f"{offset}/5000", flush=True)
    tmp.rename(path)


def score(model, root, output, target="onnx", compiled=None):
    coco, images = index(root)
    meta = json.loads((model / "manifest.json").read_text())
    if (target == "onnx") != (compiled is None):
        raise ValueError("Compiled encoder required only on boards")
    if compiled is not None:
        meta["encoder_sha256"] = sha(compiled)
    for stage in (("encoder", "decoder") if compiled is None else ("decoder",)):
        if sha(model / (stage + ".onnx")) != meta[stage + "_sha256"]:
            raise ValueError("Model digest mismatch")
    digest = hashlib.sha256()
    ious = []
    seen = set()
    if any(output.glob("*.partial")):
        raise ValueError("Unfinished evaluation shard")
    for file in sorted(output.glob("*.jsonl")):
        for line in file.read_text().splitlines():
            row = json.loads(line)
            key = row["image"]
            if key in seen or key not in coco.imgs:
                raise ValueError("Duplicate or unknown image")
            if key != images[len(seen)]:
                raise ValueError("Unexpected image order")
            seen.add(key)
            if row.get("backend", "onnx") != target:
                raise ValueError("Mixed backends")
            if any(row[k] != meta[k + "_sha256"] for k in ("encoder", "decoder")):
                raise ValueError("Mixed model pairs")
            name = coco.imgs[key]["file_name"]
            if sha(root / "val2017" / name) != row["sha256"]:
                raise ValueError("Changed image")
            digest.update(name.encode() + bytes.fromhex(row["sha256"]))
            ids = sorted(coco.getAnnIds(imgIds=[key], iscrowd=False))
            if [r[0] for r in row["instances"]] != ids:
                raise ValueError("Annotation coverage mismatch")
            for aid, common, union, token, quality in row["instances"]:
                if not (0 <= common <= union <= coco.imgs[key]["width"] * coco.imgs[key]["height"]
                        and union > 0 and token in range(4) and np.isfinite(quality)):
                    raise ValueError(f"Invalid annotation result {aid}")
                ious.append(common / union)
    if seen != set(images) or len(ious) != 36335:
        raise ValueError("Incomplete validation split")
    metrics = dict(dataset="COCO val2017", protocol="single-ground-truth-box", images=len(images),
                   instances=len(ious), dataset_sha256=digest.hexdigest(), annotation_sha256=ANNOTATION,
                   encoder_sha256=meta["encoder_sha256"], decoder_sha256=meta["decoder_sha256"],
                   backend=target, variant=meta["variant"], mean_iou=float(np.mean(ious)),
                   iou_at_50=float(np.mean(np.asarray(ious) >= 0.5)))
    with (output / "metrics.json").open("x") as stream:
        json.dump(metrics, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["evaluate", "score"])
    for key in ("root", "model", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--target", choices=["onnx", "x5", "s100", "s100p", "s600"], default="onnx")
    parser.add_argument("--compiled", type=Path)
    args = parser.parse_args()
    if args.action == "evaluate":
        evaluate(args.model, args.root, args.output, args.start, args.count, args.target, args.compiled)
    else:
        score(args.model, args.root, args.output, args.target, args.compiled)
