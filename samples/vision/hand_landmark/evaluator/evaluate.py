"""Compare two hashed runs against one single-hand XY annotation manifest."""

import argparse
import json
from pathlib import Path
import numpy as np

from utils.py_utils.assets import sha256_file
from utils.py_utils.image import read_bgr_image
from samples.vision.hand_landmark.runtime.python.pipeline import HandPipeline


def dataset(path, root):
    """Verify every input against its SHA-256 and require unique single-hand labels."""
    records = json.loads(path.read_text())
    if not records or len({r["image"] for r in records}) != len(records):
        raise ValueError("Empty dataset or duplicate image")
    for row in records:
        if sha256_file(root / row["image"]) != row["sha256"]:
            raise ValueError("Image hash mismatch")
        xy = np.array(row["xy"], float)
        if (
            xy.shape != (21, 2)
            or not np.isfinite(xy).all()
            or np.ptp(xy, axis=0).max() <= 0
        ):
            raise ValueError("Expected 21 finite nondegenerate XY labels")
    return records


def predict(args, records):
    """Save one candidate or an explicit miss per image in manifest order."""
    predictions = []
    models = [args.landmark_model]
    if args.palm_model:
        models.insert(0, args.palm_model)
    digests = [sha256_file(m) for m in models]
    model = HandPipeline(args.palm_model, args.landmark_model, args.target)
    try:
        for row in records:
            image = read_bgr_image(args.root / row["image"])
            hands = model.predict(image, max_hands=1)
            predictions.append(hands[0]["landmarks"] if hands else None)
    finally:
        model.close()
    return dict(
        target=args.target,
        models=digests,
        dataset=sha256_file(args.dataset),
        predictions=predictions,
    )


def metrics(records, predictions):
    """Compute exact normalized area under the empirical PCK curve up to 0.2."""
    if len(records) != len(predictions):
        raise ValueError("Incomplete predictions")
    errors = []
    norm = []
    for row, pred in zip(records, predictions):
        if pred is None:
            norm.extend([np.inf] * 21)
            continue
        xyz = np.asarray(pred, float)
        if xyz.shape != (21, 3) or not np.isfinite(xyz).all():
            raise ValueError("Invalid hand prediction")
        xy = np.asarray(row["xy"], float)
        distances = np.linalg.norm(xyz[:, :2] - xy, axis=1)
        errors.extend(distances)
        norm.extend(distances / np.ptp(xy, axis=0).max())
    d = np.asarray(norm)
    return {
        "PCK@0.2": float(np.mean(d <= 0.2)),
        "AUC": float(np.maximum(0, 1 - d / 0.2).mean()),
        "EPE_px": float(np.mean(errors)) if errors else None,
        "detected": len(errors) // 21,
        "total": len(records),
    }


def compare(args, records):
    """Reject changed predictions, unmatched datasets and mixed stage coverage."""
    runs = []
    for path, digest in (
        (args.fp32, args.fp32_sha256),
        (args.board, args.board_sha256),
    ):
        if sha256_file(path) != digest:
            raise ValueError("Prediction hash mismatch")
        run = json.loads(path.read_text())
        if run["dataset"] != sha256_file(args.dataset):
            raise ValueError("Dataset hash mismatch")
        runs.append(run)
    a, b = runs
    if (
        a["target"] != "onnx"
        or b["target"] not in ("x5", "s100", "s100p", "s600")
        or len(a["models"]) != len(b["models"])
        or len(a["models"]) not in (1, 2)
    ):
        raise ValueError(
            "Expected paired FP32 and board predictions with matching stages"
        )
    result = {"dataset": a["dataset"]}
    for run, digest in zip(runs, (args.fp32_sha256, args.board_sha256)):
        result[run["target"]] = dict(
            metrics=metrics(records, run["predictions"]),
            sha256=digest,
            models=run["models"],
        )
    return result


def main():
    """Write JSON and print its streaming SHA-256 for transfer verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("predict")
    run.add_argument(
        "--target", choices=("onnx", "x5", "s100", "s100p", "s600"), required=True
    )
    run.add_argument("--palm-model", type=Path)
    run.add_argument("--landmark-model", required=True, type=Path)
    pair = sub.add_parser("compare")
    for key in ("fp32", "board"):
        pair.add_argument("--" + key, type=Path, required=True)
        pair.add_argument("--" + key + "-sha256", required=True)
    args = parser.parse_args()
    records = dataset(args.dataset, args.root)
    result = (predict if args.command == "predict" else compare)(args, records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(sha256_file(args.output))


if __name__ == "__main__":
    main()
