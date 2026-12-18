# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compare the YOLOv5 classification Python and native board entry points."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import cv2
import numpy as np

from samples.vision.yolov5.evaluator.eval_v7_cls import center_crop, predictor, records


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(manifest):
    # The complete evaluator sorts by path for its digest. For parity, preserve
    # the release manifest order (e.g. class 2 comes before class 10).
    records(manifest)
    return [(i, manifest["images"][i]) for i in range(0, 10000, 100)]


def validate_ids(ids):
    if len(ids) != 5 or len(set(ids)) != 5 or min(ids) < 0 or max(ids) >= 1000:
        raise ValueError("Expected five distinct ImageNet class IDs")
    return ids


def parse_cli(text):
    hits = re.findall(r"TOP(\d+) -> id: (\d+), score:", text)
    if [int(k) for k, _ in hits] != [1, 2, 3, 4, 5]:
        raise ValueError("Missing or repeated native Top-5 predictions")
    return validate_ids([int(i) for _, i in hits])


def summarize(images):
    if [row["index"] for row in images] != list(range(0, 10000, 100)):
        raise ValueError("Expected manifest indices 0, 100, ..., 9900")
    first = sum(i["python"][0] == i["cpp"][0] for i in images)
    top5 = sum(set(i["python"]) == set(i["cpp"]) for i in images)
    return dict(top1_matches=first, top5_set_matches=top5, passed=first == 100 and top5 >= 98)


def compare(root, model, exe, backend, output):
    source = root / "manifest.json"
    manifest = json.loads(source.read_bytes())
    selection = sample(manifest)
    report = dict(platform=backend, model_sha256=digest(model), exe_sha256=digest(exe),
                  manifest_sha256=digest(source), images=[])
    predict = predictor(model, backend)
    for index, row in selection:
        path = root / "images" / row["path"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"JPEG digest mismatch at index {index}")
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        python = validate_ids([int(i) for i, _ in predict(center_crop(frame))])
        args = [str(exe.resolve()), "--task", "classify", "--resize-type", "2",
                "--topk", "5", str(model), str(path)]
        cpp = parse_cli(subprocess.check_output(args, text=True))
        report["images"].append(dict(index=index, path=row["path"], sha256=row["sha256"],
                                     python=python, cpp=cpp))
    report.update(summarize(report["images"]))
    if digest(model) != report["model_sha256"] or digest(exe) != report["exe_sha256"]:
        raise ValueError("Model or executable changed during comparison")
    with output.open("x") as stream:
        json.dump(report, stream, indent=2)
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "model", "exe", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--backend", required=True, choices=("x5", "s100", "s100p", "s600"))
    raise SystemExit(0 if compare(**vars(parser.parse_args())) else 1)
