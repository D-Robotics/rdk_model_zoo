"""Visibility-aware evaluation of up to two predicted hands per image."""

import argparse
import json
from pathlib import Path
import numpy as np

from utils.py_utils.assets import sha256_file
from utils.py_utils.image import read_bgr_image
from samples.vision.hand_landmark.runtime.python.pipeline import HandPipeline


def wholebody(annotations, root):
    """Adapt non-crowd COCO-WholeBody hands to the selfie label convention."""
    data = json.loads(annotations.read_text())
    grouped = {}
    for item in data["annotations"]:
        if item.get("iscrowd"):
            continue
        for side in ("left", "right"):
            if not item[side + "hand_valid"]:
                continue
            points = np.array(item[side + "hand_kpts"]).reshape(21, 3)
            grouped.setdefault(item["image_id"], []).append(
                dict(
                    xy=points[:, :2].tolist(),
                    visible=(points[:, 2] > 0).tolist(),
                    label="Right" if side == "left" else "Left",
                )
            )
    for image in data["images"]:
        hands = grouped.get(image["id"], [])
        if hands:
            name = image["file_name"]
            yield dict(image=name, sha256=sha256_file(root / name), hands=hands)


def match(truth, pred):
    """Maximize valid pairs then minimize total normalized error, independent of side."""
    if len(pred) > 2:
        raise ValueError("Expected max_hands=2")
    states = {0: (0.0, [])}
    for i, hand in enumerate(truth):
        xy = np.asarray(hand["xy"], float)
        mask = np.asarray(hand.get("visible", [True] * 21), bool)
        if (
            xy.shape != (21, 2)
            or mask.shape != (21,)
            or not mask.any()
            or not np.isfinite(xy[mask]).all()
        ):
            raise ValueError("Invalid joints")
        size = np.ptp(xy[mask], axis=0).max()
        if size <= 0:
            raise ValueError("Degenerate hand")
        previous = states.copy()
        for j, candidate in enumerate(pred):
            xyz = np.asarray(candidate["landmarks"], float)
            if xyz.shape != (21, 3) or not np.isfinite(xyz).all():
                raise ValueError("Invalid prediction")
            d = np.linalg.norm(xyz[mask, :2] - xy[mask], axis=1) / size
            if d.mean() > 0.2:
                continue
            for used, (cost, pairs) in previous.items():
                new = used | (1 << j)
                total = cost + float(d.mean())
                if new != used and (new not in states or total < states[new][0]):
                    states[new] = (total, pairs + [(i, j, int((d <= 0.2).sum()))])
    return min(states.values(), key=lambda s: (-len(s[1]), s[0]))[1]


def summarize(rows, outputs):
    if not rows or len(rows) != len(outputs):
        raise ValueError("Incomplete run")
    gt = det = matched = points = correct = neg = fp = 0
    confusion = {k: {"Left": 0, "Right": 0} for k in ("Left", "Right")}
    for row, out in zip(rows, outputs):
        truth = row["hands"]
        gt += len(truth)
        det += len(out)
        points += sum(sum(h.get("visible", [True] * 21)) for h in truth)
        if not truth:
            neg += 1
            fp += bool(out)
        for i, j, hits in match(truth, out):
            matched += 1
            correct += hits
            confusion[truth[i]["label"]][out[j]["label"]] += 1
    return dict(
        images=len(rows),
        hands=gt,
        predictions=det,
        matched=matched,
        precision=matched / det if det else None,
        recall=matched / gt if gt else None,
        pck_02=correct / points if points else None,
        confusion=confusion,
        side_accuracy=(
            sum(confusion[k][k] for k in confusion) / matched if matched else None
        ),
        empty_images=neg,
        empty_false_positives=fp,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["dataset", "root", "output", "palm", "landmark"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--target", choices=["onnx", "x5", "s100", "s100p", "s600"], required=True
    )
    parser.add_argument("--wholebody", action="store_true")
    args = parser.parse_args()
    rows = (
        list(wholebody(args.dataset, args.root))
        if args.wholebody
        else json.loads(args.dataset.read_text())
    )
    model = HandPipeline(args.palm, args.landmark, args.target)
    outputs = []
    try:
        for row in rows:
            path = args.root / row["image"]
            if sha256_file(path) != row["sha256"]:
                raise ValueError("Image hash mismatch")
            outputs.append(model.predict(read_bgr_image(path), max_hands=2))
    finally:
        model.close()
    result = dict(
        target=args.target,
        models=[sha256_file(args.palm), sha256_file(args.landmark)],
        dataset=sha256_file(args.dataset),
        metrics=summarize(rows, outputs),
        predictions=outputs,
    )
    args.output.write_text(json.dumps(result, allow_nan=False))
    print(sha256_file(args.output))


if __name__ == "__main__":
    main()
