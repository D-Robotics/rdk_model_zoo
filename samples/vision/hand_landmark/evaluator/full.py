"""Paired full-split inference. Retain both end-to-end and GT-crop predictions."""

import argparse
from contextlib import nullcontext
import gzip
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
from utils.py_utils.assets import sha256_file
from samples.vision.hand_landmark.runtime.python.pipeline import HandPipeline, ROI

ARCHIVE = "7f1968695971479149e28c0fe9495fabee930c48d171cfba739cfd7eeca35712"
COUNT = 3960


def digest(data):
    return hashlib.sha256(data).hexdigest()


def oracle(xy):
    """Upright square around all joints. Use only for the isolated landmark run."""
    x, y = xy[9] - xy[0]
    angle = math.atan2(x, -y)
    c, s = math.cos(angle), math.sin(angle)
    rot = np.array([[c, -s], [s, c]])
    points = xy @ rot
    lo, hi = points.min(0), points.max(0)
    center = (lo + hi) / 2 @ rot.T
    return ROI(*center, 1.5 * max(hi - lo), angle)


def prepare(archive, output):
    if sha256_file(archive) != ARCHIVE:
        raise ValueError("Expected the annotated FreiHAND v2 evaluation archive")
    rows = []
    with ZipFile(archive) as z:
        xyz = np.array(json.loads(z.read("evaluation_xyz.json")))
        cameras = np.array(json.loads(z.read("evaluation_K.json")))
        if xyz.shape != (COUNT, 21, 3) or cameras.shape != (COUNT, 3, 3):
            raise ValueError("Incomplete annotations")
        for i, (joints, k) in enumerate(zip(xyz, cameras)):
            name = f"evaluation/rgb/{i:08d}.jpg"
            q = joints @ k.T
            if not np.all(q[:, 2] > 0):
                raise ValueError(name)
            xy = q[:, :2] / q[:, 2:]
            rows.append(
                dict(
                    image=name,
                    sha256=digest(z.read(name)),
                    xy=xy.tolist(),
                    xyz=joints.tolist(),
                    roi=vars(oracle(xy)),
                )
            )
    output.write_text(json.dumps(rows, allow_nan=False))
    print(sha256_file(output))


def infer(model, image, row):
    regions = model.palm.predict(image, max_hands=1)
    hand = model.landmark.predict(image, regions[0], hand_thres=0) if regions else None
    crop = model.landmark.predict(image, ROI(**row["roi"]), hand_thres=0)
    return dict(image=row["image"], pipeline=hand, oracle_roi=crop)


def run(args):
    rows = json.loads(args.dataset.read_bytes())
    if not rows or len({row["image"] for row in rows}) != len(rows):
        raise ValueError("Empty or duplicate input")
    identity = dict(
        target=args.target,
        models=[sha256_file(args.palm), sha256_file(args.landmark)],
        dataset=sha256_file(args.dataset),
        protocol="fh-v1",
    )
    args.output.mkdir(exist_ok=True, parents=True)
    model = HandPipeline(args.palm, args.landmark, args.target)
    try:
        with ZipFile(args.root) if args.root.is_file() else nullcontext() as z:
            for start in range(0, len(rows), 100):
                dest = args.output / f"{start:05d}.json.gz"
                batch = rows[start : start + 100]
                if dest.exists():
                    old = json.loads(gzip.decompress(dest.read_bytes()))
                    if old["identity"] != identity or [
                        p["image"] for p in old["rows"]
                    ] != [r["image"] for r in batch]:
                        raise ValueError("Mismatched checkpoint")
                    continue
                results = []
                for row in batch:
                    path = Path(row["image"])
                    if path.is_absolute() or ".." in path.parts:
                        raise ValueError("Invalid image path")
                    data = z.read(str(path)) if z else (args.root / path).read_bytes()
                    if digest(data) != row["sha256"]:
                        raise ValueError(path)
                    image = cv2.imdecode(
                        np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR
                    )
                    results.append(infer(model, image, row))
                payload = json.dumps(
                    dict(identity=identity, rows=results), allow_nan=False
                ).encode()
                tmp = dest.with_suffix(".part")
                tmp.write_bytes(gzip.compress(payload, compresslevel=2, mtime=0))
                tmp.replace(dest)
                print(start + len(batch), len(rows), sha256_file(dest), flush=True)
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="mode", required=True)
    build = command.add_parser("prepare")
    build.add_argument("--archive", type=Path, required=True)
    predict = command.add_parser("predict")
    predict.add_argument(
        "--target", choices=["x5", "s100", "s100p", "s600", "onnx"], required=True
    )
    for arg in ("root", "dataset", "palm", "landmark"):
        predict.add_argument("--" + arg, type=Path, required=True)
    for p in (build, predict):
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.archive, args.output)
    else:
        run(args)


if __name__ == "__main__":
    main()
