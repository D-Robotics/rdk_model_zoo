# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Build the complete scene-text-obb validation split from local COCO-Text v2 and HierText."""
import argparse
import gzip
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np


def coco_validation(row):
    return row["set"] != "train" and hashlib.sha256(str(row["id"]).encode()).digest()[0] < 128


def polygon_line(vertices, width, height):
    points = np.array(vertices, dtype=np.float32).reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError("Non-finite text coordinates")
    if len(points) < 3 or cv2.contourArea(points) < 1:
        return None
    size = np.array([width, height], dtype=np.float32)
    np.clip(points, 0, size - 1, out=points)
    points /= size
    return "0 " + " ".join(f"{v:.7f}" for v in points.flat)


def samples(source):
    with zipfile.ZipFile(source / "cocotext.v2.zip") as archive:
        coco = json.loads(archive.read("cocotext.v2.json"))
    for key, row in sorted(coco["imgs"].items()):
        if coco_validation(row):
            name = row["file_name"].removeprefix("COCO_train2014_")
            annotations = [coco["anns"][str(i)] for i in coco["imgToAnns"].get(key, [])]
            yield "coco-text", source / "images", name, [
                a["mask"] for a in annotations if a["legibility"] == "legible"]
    with gzip.open(source / "validation.jsonl.gz", "rt", encoding="utf-8") as stream:
        for row in json.load(stream)["annotations"]:
            yield "hiertext", source / "validation", row["image_id"] + ".jpg", [
                word["vertices"] for paragraph in row["paragraphs"] for line in paragraph["lines"]
                for word in line["words"] if word["legible"]]


def prepare(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = {"coco-text": 0, "hiertext": 0}
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "scene-text"
        for dataset, folder, name, polygons in samples(source):
            if Path(name).name != name or not name.endswith(".jpg"):
                raise ValueError(name)
            src = folder / name
            data = src.read_bytes()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot decode {src}")
            height, width = image.shape[:2]
            lines = [polygon_line(p, width, height) for p in polygons]
            labels = "".join(line + "\n" for line in lines if line).encode()
            base = root / dataset / "val"
            target = base / "images" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (base / "labels").mkdir(exist_ok=True)
            if target.exists():
                raise ValueError(f"Duplicate {name}")
            try:
                os.link(src, target)
            except OSError:
                shutil.copyfile(src, target)
            (base / "labels" / Path(name).with_suffix(".txt")).write_bytes(labels)
            digest.update(f"{dataset}/{name}\n".encode())
            digest.update(hashlib.sha256(data).digest())
            digest.update(hashlib.sha256(labels).digest())
            counts[dataset] += 1
        if counts != {"coco-text": 4927, "hiertext": 1724}:
            raise ValueError(f"Incomplete split: {counts}")
        receipt = dict(counts=counts, sha256=digest.hexdigest())
        (root / "validation.json").write_text(json.dumps(receipt, indent=2) + "\n")
        root.rename(destination)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="cocotext.v2.zip, images/, validation.jsonl.gz and validation/")
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(prepare(args.source, args.destination))
