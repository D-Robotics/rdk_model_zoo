# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Capture hardware results and compare a pinned FP32 model on the same ROIs."""

import argparse
import json
from pathlib import Path
import numpy as np
from utils.py_utils.assets import sha256_file
from utils.py_utils.image import read_bgr_image
from samples.vision.rtmpose.runtime.python import pose, cli

DATASETS = {
    "coco": ("body-17",),
    "wholebody": ("wholebody-133", "hand-21"),
    "onehand10k": ("hand-21",),
}
SIGMAS = Path(__file__).with_name("sigmas.json")


def regions(data, dataset, variant):
    """Enumerate non-crowd GT regions in annotation order, left before right."""
    if variant not in DATASETS[dataset]:
        raise ValueError("Invalid dataset and variant")
    images = {i["id"]: i["file_name"] for i in data["images"]}
    rows = []
    for ann in data["annotations"]:
        if ann.get("iscrowd"):
            continue
        hands = variant == "hand-21" and dataset == "wholebody"
        for side in (("lefthand", "righthand") if hands else ("",)):
            if side and not ann[side + "_valid"]:
                continue
            points = ann[side + "_kpts" if side else "keypoints"]
            if len(points) != (63 if variant == "hand-21" else 51):
                raise ValueError("Wrong annotation format")
            # WholeBody may have valid part labels without a body label.
            if variant == "wholebody-133":
                for part, count in (
                    ("foot", 6),
                    ("face", 68),
                    ("lefthand", 21),
                    ("righthand", 21),
                ):
                    labels = ann[part + "_kpts"]
                    if len(labels) != count * 3:
                        raise ValueError("Wrong annotation format for " + part)
                    points = points + labels
            if not any(points[2::3]):
                continue
            a, b, w, h = ann[side + "_box" if side else "bbox"]
            if min(w, h) <= 0:
                continue
            rows.append(
                (ann, side, images[ann["image_id"]], cli.box([a, b, a + w, b + h]))
            )
    if not rows:
        raise ValueError("No annotated ROIs")
    return rows


def identity(a, rows):
    """Bind predictions to model pair, preprocessing source and dataset contents."""
    files = {
        name: sha256_file(a.images / name) for name in sorted({r[2] for r in rows})
    }
    return dict(
        target=a.target,
        variant=a.variant,
        dataset=a.dataset,
        images=files,
        annotations=sha256_file(a.annotations),
        model=sha256_file(a.model_path),
        onnx=sha256_file(a.onnx),
        evaluator=sha256_file(Path(__file__)),
        pose=sha256_file(Path(pose.__file__)),
        cli=sha256_file(Path(cli.__file__)),
        sigmas=sha256_file(SIGMAS),
    )


def capture(a, rows, source):
    """Persist board keypoints, returning a digest to retain independently."""
    model = pose.RTMPose(a.model_path, a.target, a.variant)
    try:
        results = [
            model.predict(read_bgr_image(a.images / name), box).tolist()
            for _, _, name, box in rows
        ]
    finally:
        model.close()
    with a.capture.open("x") as f:
        json.dump(dict(source=source, points=results), f, allow_nan=False)
    print(sha256_file(a.capture))


def verify(path, digest, source, count):
    if sha256_file(path) != digest:
        raise ValueError("Capture digest mismatch")
    saved = json.loads(path.read_text())
    if saved["source"] != source:
        raise ValueError("Model, code or dataset mismatch")
    points = np.asarray(saved["points"], np.float32)
    if (
        points.shape != (count, cli.PROFILES[source["variant"]][2], 3)
        or not np.isfinite(points).all()
    ):
        raise ValueError("Invalid capture")
    return points


def pck(rows, points):
    """Average visible-joint success rates over joints with annotations."""
    truth = np.array([r[0]["keypoints"] for r in rows]).reshape(-1, 21, 3)
    visible = truth[:, :, 2] > 0
    size = np.array([max(r[0]["bbox"][2:]) for r in rows])
    hit = (
        np.linalg.norm(points[:, :, :2] - truth[:, :, :2], axis=2) < 0.2 * size[:, None]
    )
    count = visible.sum(0)
    return {
        "PCK@0.2": float(((hit & visible).sum(0)[count > 0] / count[count > 0]).mean())
    }


def metrics(a, rows, points):
    """Evaluate GT-box predictions using COCO OKS or OneHand10K PCK."""
    if a.dataset == "onehand10k":
        return pck(rows, points)
    from xtcocotools.coco import COCO
    from xtcocotools.cocoeval import COCOeval

    sigmas = np.array(json.loads(SIGMAS.read_text()))
    kinds = {
        "body-17": {"keypoints": sigmas[:17]},
        "wholebody-133": {"keypoints_wholebody": sigmas},
        "hand-21": {
            "keypoints_lefthand": sigmas[91:112],
            "keypoints_righthand": sigmas[112:],
        },
    }
    scores = {}
    for kind, sigma in kinds[a.variant].items():
        detections = []
        for (ann, side, _, _), p in zip(rows, points):
            if side and not kind.endswith(side):
                continue
            score = float(p[:, 2].mean())
            rec = dict(
                image_id=ann["image_id"],
                category_id=ann["category_id"],
                score=score,
                bbox=ann[side + "_box" if side else "bbox"],
            )
            if side:
                rec[side + "_kpts"] = p.flatten().tolist()
                rec[side + "_score"] = score
            else:
                rec["keypoints"] = p[:17].flatten().tolist()
                if len(p) == 133:
                    for key, start, end in [
                        ("foot", 17, 23),
                        ("face", 23, 91),
                        ("lefthand", 91, 112),
                        ("righthand", 112, 133),
                    ]:
                        rec[key + "_kpts"] = p[start:end].flatten().tolist()
                    rec["wholebody_score"] = score
            detections.append(rec)
        if not detections:
            raise ValueError("Missing detections for " + kind)
        gt = COCO(str(a.annotations))
        ev = COCOeval(gt, gt.loadRes(detections), kind, sigma)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
        scores[kind + "_AP"] = float(ev.stats[0])
    return scores


def score(a, rows, source):
    import onnxruntime as ort

    board = verify(a.capture, a.sha256, source, len(rows))
    runtime = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
    fp = []
    for _, _, name, box in rows:
        crop, ctx = pose.crop_roi(read_bgr_image(a.images / name), box, a.variant)
        raw = runtime.run(list(pose.NAMES), {"image": pose.normalized(crop)})
        fp.append(pose.decode(raw, ctx, a.variant))
    report = dict(
        capture_sha256=a.sha256,
        source=source,
        count=len(rows),
        board=metrics(a, rows, board),
        fp32=metrics(a, rows, np.stack(fp)),
    )
    with a.report.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("capture", "score"):
        cmd = sub.add_parser(mode)
        for key, choices in [
            ("dataset", DATASETS),
            ("variant", cli.PROFILES),
            ("target", cli.MARCH),
        ]:
            cmd.add_argument("--" + key, choices=choices, required=True)
        for key in ("annotations", "images", "model-path", "onnx", "capture"):
            cmd.add_argument("--" + key, type=Path, required=True)
        if mode == "score":
            cmd.add_argument("--sha256", required=True)
            cmd.add_argument("--report", type=Path, required=True)
    a = p.parse_args()
    cli.check_path(a.model_path, a.target)
    rows = regions(json.loads(a.annotations.read_text()), a.dataset, a.variant)
    source = identity(a, rows)
    (capture if a.mode == "capture" else score)(a, rows, source)


if __name__ == "__main__":
    main()
