# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Measure YOLO26 semantic class maps on ADE20K or Cityscapes validation."""

import argparse
import ast
import hashlib
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))


CITY_IDS = (7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33)
CITY_NAMES = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
    "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle",
)
EXPECTED = {"ade20k": 2000, "cityscapes": 500}


def validate_names(dataset, metadata):
    """Check the exported channel order before comparing predictions to train IDs."""
    names = ast.literal_eval(metadata)
    if isinstance(names, dict):
        if set(names) == set(map(str, range(len(names)))):
            names = {int(k): v for k, v in names.items()}
        if set(names) != set(range(len(names))):
            raise ValueError("Expected contiguous class indices starting at zero")
        names = [names[i] for i in range(len(names))]
    if not isinstance(names, (list, tuple)) or len(names) != int((label_lut(dataset) != 255).sum()):
        raise ValueError("Checkpoint and evaluation dataset have different class counts")
    if dataset == "cityscapes" and tuple(names) != CITY_NAMES:
        raise ValueError("Expected Cityscapes channels ordered by train ID")


def read_mask(path, dataset):
    """Keep Cityscapes label IDs intact. Color and instance masks are not label IDs."""
    flag = cv2.IMREAD_UNCHANGED if dataset == "cityscapes" else cv2.IMREAD_GRAYSCALE
    mask = cv2.imread(str(path), flag)
    if mask is None or mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError(f"Expected a single-channel 8-bit mask at {path}")
    if dataset == "cityscapes" and np.any((mask > 33) & (mask != 255)):
        raise ValueError(f"Unexpected Cityscapes label ID at {path}")
    return mask


def validation_pairs(root, dataset):
    """Require one distinct source mask per image and the full official split."""
    if dataset == "ade20k":
        images = root / "images/validation"
        labels = root / "annotations/validation"
        pairs = [(p, labels / (p.stem + ".png")) for p in sorted(images.glob("*.jpg"))]
    else:
        images = root / "leftImg8bit/val"
        labels = root / "gtFine/val"
        pairs = [(p, labels / p.parent.name / p.name.replace("_leftImg8bit.png", "_gtFine_labelIds.png"))
                 for p in sorted(images.glob("*/*_leftImg8bit.png"))]
    if len(pairs) != EXPECTED[dataset]:
        raise ValueError(f"Expected {EXPECTED[dataset]} images in {images}, got {len(pairs)}")
    for _, mask in pairs:
        if not mask.is_file():
            raise FileNotFoundError(mask)
    return pairs


def label_lut(dataset):
    ids = CITY_IDS if dataset == "cityscapes" else range(1, 151)
    lut = np.full(256, 255, dtype=np.uint8)
    lut[list(ids)] = np.arange(len(ids))
    return lut


def prepare(image, mask, lut, size=640):
    """Long-side resize then centered padding, matching square validation."""
    h, w = image.shape[:2]
    if mask.shape != (h, w):
        raise ValueError("Image and mask dimensions differ")
    ratio = size / max(h, w)
    width, height = [min(size, math.ceil(d * ratio)) for d in (w, h)]
    x, y = (size - width) // 2, (size - height) // 2
    canvas = np.full((size, size, 3), 114, np.uint8)
    target = np.full((size, size), 255, np.uint8)
    region = np.s_[y:y + height, x:x + width]
    canvas[region] = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    target[region] = cv2.resize(lut[mask], (width, height), interpolation=cv2.INTER_NEAREST)
    return canvas, target


def accumulate(matrix, target, prediction):
    classes = len(matrix)
    if prediction.shape != target.shape or prediction.dtype.kind not in "iu":
        raise ValueError("Expected integer prediction with target dimensions")
    if prediction.min() < 0 or prediction.max() >= classes:
        raise ValueError("Predicted class outside label range")
    valid = target != 255
    indices = target[valid].astype(np.int64) * classes + prediction[valid].astype(np.int64)
    matrix += np.bincount(indices, minlength=classes ** 2).reshape(matrix.shape)


def summarize(matrix):
    intersection = matrix.diagonal()
    counts = matrix.sum(axis=1)
    union = counts + matrix.sum(axis=0) - intersection
    present = counts > 0
    if not present.any():
        raise ValueError("No labeled pixels")
    iou = np.divide(intersection, union, out=np.zeros(len(matrix)), where=union > 0)
    return {"miou": float(iou[present].mean()), "pixel_accuracy": float(intersection.sum() / counts.sum()),
            "valid_pixels": int(counts.sum()), "per_class_iou": iou.tolist(), "target_counts": counts.tolist()}


def evaluate(pairs, dataset, predict):
    lut = label_lut(dataset)
    classes = int((lut != 255).sum())
    matrix = np.zeros((classes, classes), dtype=np.int64)
    digest = hashlib.sha256()
    for index, (path, label) in enumerate(pairs, 1):
        image = cv2.imread(str(path))
        mask = read_mask(label, dataset)
        if image is None:
            raise ValueError(f"Unreadable pair {path} {label}")
        digest.update(path.name.encode() + b"\0" + image.tobytes() + mask.tobytes())
        canvas, target = prepare(image, mask, lut)
        accumulate(matrix, target, predict(canvas))
        if index % 100 == 0:
            print(f"{index}/{len(pairs)} images", flush=True)
    return dict(summarize(matrix), dataset=dataset, images=len(pairs), decoded_sha256=digest.hexdigest(),
                input_size=640, confusion_matrix=matrix.tolist())


def decode_onnx(values, classes):
    """Decode a static class map or the float graph used for BPU conversion."""
    if values.shape == (1, 640, 640) and values.dtype.kind in "iu":
        return values[0]
    if values.shape != (1, classes, 80, 80) or values.dtype != np.float32:
        raise ValueError("Expected an integer class map or NCHW float32 semantic logits")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite semantic logits")
    from samples.vision.ultralytics_yolo.runtime.python.dense_output import semantic_map

    return semantic_map(values, classes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=EXPECTED)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--backend", choices=("onnx", "x5", "s100", "s100p", "s600"), default="onnx")
    args = parser.parse_args()
    if not 0 <= args.limit <= EXPECTED[args.dataset]:
        parser.error("limit must be 0 or a valid subset size")
    pairs = validation_pairs(args.root, args.dataset)
    if args.limit:
        pairs = pairs[:args.limit]
    if args.backend == "onnx":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(args.model), opts, providers=["CPUExecutionProvider"])
        image_input, = session.get_inputs()
        output, = session.get_outputs()
        classes = int((label_lut(args.dataset) != 255).sum())
        if image_input.shape != [1, 3, 640, 640] or image_input.type != "tensor(float)":
            raise ValueError("Expected NCHW float32 input at 640x640")
        if output.shape not in ([1, 640, 640], [1, classes, 80, 80]):
            raise ValueError("Expected the class map or pre-upsampling semantic logits")
        names = session.get_modelmeta().custom_metadata_map.get("names")
        if names:
            validate_names(args.dataset, names)

        def predict(canvas):
            rgb = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
            return decode_onnx(session.run(None, {image_input.name: rgb})[0], classes)
        backend = "onnxruntime-cpu"
        version = ort.__version__
    else:
        from samples.vision.ultralytics_yolo.runtime.python.dense_output import DenseOutput

        model = DenseOutput(args.model, args.backend, classes=int((label_lut(args.dataset) != 255).sum()))
        predict = model.predict
        backend = args.backend
        import hbm_runtime
        version = getattr(hbm_runtime, "__version__", None)

    result = evaluate(pairs, args.dataset, predict)
    result.update(full_split=len(pairs) == EXPECTED[args.dataset], backend=backend,
                  runtime_version=version, model=args.model.name,
                  model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest())
    if args.backend == "onnx":
        result["onnx_output"] = "class_map" if len(output.shape) == 3 else "logits_nchw"
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(f"mIoU={result['miou']:.6f} pixel_accuracy={result['pixel_accuracy']:.6f}")


if __name__ == "__main__":
    main()
