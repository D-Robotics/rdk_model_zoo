# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Stream ADE20K validation or compare Python and native 640-square class IDs."""

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from samples.vision.yolo26_semseg.runtime.python.semseg import (
    YOLO26SemSeg,
    letterbox,
    semantic_map,
)


def check_output(path):
    """Probe real write access before model construction without truncating files."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    with NamedTemporaryFile(dir=path.parent):
        pass


def model_sha256(path):
    """Hash the artifact with a bounded working set."""
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read_mask(path, limit=150):
    """Reject color, non-byte and out-of-range masks without implicit conversion."""
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.ndim != 2 or mask.dtype != np.uint8 or mask.max() > limit:
        raise ValueError(f"Invalid ID mask {path}")
    return mask


def accumulate(matrix, target, prediction):
    """Update counts for valid target pixels without retaining predictions."""
    classes = len(matrix)
    if prediction.shape != target.shape or prediction.dtype.kind not in "iu":
        raise ValueError("Expected integer prediction with target dimensions")
    if prediction.min() < 0 or prediction.max() >= classes:
        raise ValueError("Predicted class outside label range")
    valid = target != 255
    indices = target[valid].astype(np.int64) * classes + prediction[valid].astype(
        np.int64
    )
    matrix += np.bincount(indices, minlength=classes**2).reshape(matrix.shape)


def summarize(matrix):
    """Report target-present macro IoU and micro pixel accuracy."""
    intersection = matrix.diagonal()
    counts = matrix.sum(axis=1)
    union = counts + matrix.sum(axis=0) - intersection
    present = counts > 0
    if not present.any():
        raise ValueError("No labeled pixels")
    iou = np.divide(intersection, union, out=np.zeros(len(matrix)), where=union > 0)
    return {
        "miou": float(iou[present].mean()),
        "pixel_accuracy": float(intersection.sum() / counts.sum()),
        "valid_pixels": int(counts.sum()),
        "per_class_iou": iou.tolist(),
        "target_counts": counts.tolist(),
    }


def onnx_predictor(path):
    """Accept the original class map or the extracted static logits."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (image,) = session.get_inputs()
    (output,) = session.get_outputs()
    names = ast.literal_eval(
        session.get_modelmeta().custom_metadata_map.get("names", "[]")
    )
    if (
        not isinstance(names, (list, tuple, dict))
        or len(names) != 150
        or (
            isinstance(names, dict)
            and set(map(str, names)) != set(map(str, range(150)))
        )
    ):
        raise ValueError("Expected 150 indexed ADE20K classes")

    def predict(canvas):
        rgb = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        (data,) = session.run([output.name], {image.name: rgb})
        if data.shape == (1, 640, 640) and data.dtype.kind in "iu":
            return data[0]
        if data.dtype != np.float32:
            raise ValueError("Expected float32 logits")
        return semantic_map(data)

    return predict


def evaluate(root, images, predict):
    """Accumulate target rows and prediction columns with void and padding ignored."""
    matrix = np.zeros((150, 150), np.int64)
    for path in images:
        image = cv2.imread(str(path))
        mask = read_mask(root / "annotations/validation" / (path.stem + ".png"))
        if image is None or image.shape[:2] != mask.shape:
            raise ValueError(f"Invalid image/mask pair {path}")
        canvas, roi = letterbox(image)
        target = np.full((640, 640), 255, np.uint8)
        target[roi] = cv2.resize(
            mask, target[roi].shape[::-1], interpolation=cv2.INTER_NEAREST
        ) - np.uint8(1)
        accumulate(matrix, target, predict(canvas))
    return dict(summarize(matrix), confusion_matrix=matrix.tolist())


def parity(images, predict, cpp_dir):
    """Compare every pixel including the padded margin on a deterministic subset."""
    mismatches = {}
    for path in images:
        native = read_mask(cpp_dir / (path.stem + ".png"), 149)
        if native.shape != (640, 640):
            raise ValueError("Expected 640x640 native IDs")
        labels = predict(cv2.imread(str(path)))
        mismatches[path.name] = int(np.count_nonzero(native != labels))
    return dict(different_pixels=sum(mismatches.values()), per_image=mismatches)


def main(argv=None):
    """Validate inputs, stream predictions and publish a new JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    for mode in ("eval", "parity"):
        sub = subs.add_parser(mode)
        boards = ["x5", "s100", "s100p", "s600"]
        sub.add_argument(
            "--backend",
            choices=boards if mode == "parity" else ["onnx", *boards],
            required=True,
        )
        for key in ("root", "model", "output"):
            sub.add_argument("--" + key, type=Path, required=True)
        if mode == "parity":
            sub.add_argument("--cpp-dir", type=Path, required=True)
    a = parser.parse_args(argv)
    check_output(a.output)
    images = sorted((a.root / "images/validation").glob("*.jpg"))
    if len(images) != 2000:
        raise ValueError("Expected all 2000 validation images")
    digest = model_sha256(a.model)
    model = None
    if a.backend == "onnx":
        predict = onnx_predictor(a.model)
    else:
        model = YOLO26SemSeg(a.model, a.backend)

        def predict(image):
            return model.predict(image).canvas

    try:
        if a.mode == "parity":
            images = images[:100]
            report = parity(images, predict, a.cpp_dir)
        else:
            report = evaluate(a.root, images, predict)
    finally:
        if model is not None:
            model.close()
    report.update(
        mode=a.mode,
        backend=a.backend,
        images=len(images),
        model_sha256=digest,
        dataset="ade20k",
    )
    with a.output.open("x") as stream:
        json.dump(report, stream, indent=2)
    return int(bool(report.get("different_pixels")))


if __name__ == "__main__":
    raise SystemExit(main())
