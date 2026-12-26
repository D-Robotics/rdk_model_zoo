# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Capture YOLOv8-Human branches without assigning meanings to the attributes."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from utils.py_utils.quantization import dequantize_tensor, validate_scale_quantization

SHAPES = {f"s{stride}_cv{branch}": (1, channels, 640 // stride, 640 // stride)
          for stride in (8, 16, 32)
          for branch, channels in enumerate((64, 1, 16, 16, 16, 2, 6), 2)}


def digest(path):
    with path.open("rb") as source:
        h = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def canonical(outputs, roles=None, quantization=None):
    """Use exact names or a verified bijection. Three branches share each 16-channel shape."""
    if roles is None:
        roles = {key: key for key in SHAPES}
    if (set(roles) != set(SHAPES) or len(outputs) != len(SHAPES)
            or set(roles.values()) != set(outputs)):
        raise ValueError("Expected a one-to-one assignment of all 21 Human branches")
    result = {}
    for role, shape in SHAPES.items():
        name = roles[role]
        x = np.asarray(outputs[name])
        if x.dtype.kind in "iu":
            info = (quantization or {}).get(name)
            validate_scale_quantization(info, x.shape)
            x = dequantize_tensor(x, info)
        n, c, h, w = shape
        if x.shape == (n, h, w, c):
            x = x.transpose(0, 3, 1, 2)
        if x.shape != shape or x.dtype.kind != "f":
            raise ValueError(f"Invalid output for {role}: {x.shape}, {x.dtype}")
        y = np.ascontiguousarray(x, dtype=np.float32)
        if not np.isfinite(y).all():
            raise ValueError(f"Nonfinite output for {role}")
        result[role] = y
    return result


def infer(model, target, frame, roles):
    if frame is None or frame.shape != (640, 640, 3) or frame.dtype != np.uint8:
        raise ValueError("Supply a pre-letterboxed 640x640 BGR image")
    if target == "onnx":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        x = frame[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        names = [item.name for item in session.get_outputs()]
        return canonical(dict(zip(names, session.run(None, {"images": x}))), roles)

    from samples.vision.ultralytics_yolo.runtime.python.backend import RuntimeMetadata, bind_nv12_inputs
    from samples.vision.ultralytics_yolo.runtime.python.cli import resolve_platform
    from utils.py_utils.image import bgr_to_nv12_planes
    from utils.py_utils.runtime import RuntimeSession

    session = RuntimeSession(model, target=target)
    session.load()
    if len(session.runtime.model_names) != 1:
        raise ValueError("Expected one compiled model")
    meta = RuntimeMetadata.from_runtime(session.runtime)
    binding = bind_nv12_inputs(resolve_platform(target), meta.model_name, meta.input_names,
                               meta.input_shapes, meta.input_dtypes, input_shape_override=(640, 640),
                               allow_packed_nhwc=True)
    result = session.run(binding.build(*bgr_to_nv12_planes(frame)))[meta.model_name]
    if set(result) != set(meta.output_names) or any(
            tuple(meta.output_shapes[key]) != np.shape(value) for key, value in result.items()):
        raise ValueError("Board outputs differ from compiled descriptors")
    return canonical(result, roles, meta.output_quantization)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--target", choices=("onnx", "x5", "s100", "s100p", "s600"), required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--roles", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    mapping = json.loads(args.roles.read_text()) if args.roles else None
    tensors = infer(args.model, args.target, cv2.imread(str(args.image)), mapping)
    args.output.mkdir(parents=True, exist_ok=False)
    dest = args.output / "branches.npz"
    np.savez(dest, **tensors)
    report = dict(model_sha256=digest(args.model), image_sha256=digest(args.image),
                  target=args.target, roles=mapping, outputs_sha256=digest(dest),
                  shapes={k: v.shape for k, v in tensors.items()})
    (args.output / "capture.json").write_text(json.dumps(report, indent=2) + "\n")
