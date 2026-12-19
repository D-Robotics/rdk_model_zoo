# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export YOLOv8-Human raw convolution branches without inferring attribute semantics."""
import argparse
import hashlib
import io
import json
import pickle
import tempfile
import types
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

PINS = {
    "yolov8n-human.pt": "68cdfac57fd91a927de635f024cdddef46ab174ebf63cf0107a0836f0180260c",
    "yolov8s-human.pt": "9cba258bb186070b20679ebc0118dfaaa4f2425d0b84943ec2344e747f5300c9",
    "yolov8m-human.pt": "3ed9fd6e4f7207b507fb2dcddbf0aaa5d17038809c2a20066a7b084534909e71",
    "yolov8l-human.pt": "2d8c8265d4d1eed79dbce7b75c78b87b01b909936ed367c8686ec9c9192e730b",
    "yolov8x-human.pt": "d70653bc1d3ec8d52da2492007d14345ca73ebee953def48340b53c865f6ea7d"
}
CHANNELS = (64, 1, 16, 16, 16, 2, 6)
STRIDES = (8, 16, 32)


class HumanUnpickler(pickle.Unpickler):
    """Resolve missing training types only on verified historical checkpoints."""

    def find_class(self, module, name):
        from ultralytics.nn.modules.head import Detect
        from ultralytics.nn.tasks import DetectionModel
        mapping = {
            ("ultralytics.nn.tasks", "HumanModel"): DetectionModel,
            ("ultralytics.nn.modules.head", "HumanDetect"): Detect,
            ("ultralytics.utils.loss", "v8HumanLoss"): types.SimpleNamespace,
            ("dill._dill", "_load_type"): {"set": set}.__getitem__,
        }
        key = module, name
        if key in mapping:
            return mapping[key]
        return super().find_class(module, name)


def branches(head, features):
    return tuple(getattr(head, f"cv{j}")[i](x) for i, x in enumerate(features) for j in range(2, 9))


def load(weights):
    data = weights.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS.get(weights.name):
        raise ValueError("Expected a pinned YOLOv8-Human checkpoint")
    loader = types.SimpleNamespace(Unpickler=HumanUnpickler, __name__="human_compat")
    model = torch.load(io.BytesIO(data), map_location="cpu", pickle_module=loader, weights_only=False)["model"]
    head = model.model[-1]
    if (model.names != {0: "person"} or head.f != [15, 18, 21] or
            (head.nl, head.nc, head.reg_max) != (3, 1, 16)):
        raise ValueError("Unexpected HumanDetect structure")
    head.forward = types.MethodType(branches, head)
    return model.float().eval()


def prepare(image):
    h, w = image.shape[:2]
    scale = 640 / max(h, w)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (640 - width) // 2, (640 - height) // 2
    canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
    canvas[top:top + height, left:left + width] = cv2.resize(image, (width, height))
    return torch.from_numpy(canvas[:, :, ::-1].copy()).permute(2, 0, 1).unsqueeze(0).float() / 255


@torch.no_grad()
def export(weights, image, opset, output):
    if output.exists():
        raise FileExistsError(output)
    frame = cv2.imread(str(image))
    if frame is None:
        raise ValueError("Unreadable verification image")
    model = load(weights)
    example = prepare(frame)
    names = [f"s{s}_cv{j}" for s in STRIDES for j in range(2, 9)]
    shapes = [(1, c, 640 // s, 640 // s) for s in STRIDES for c in CHANNELS]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        graph = Path(td) / "human.onnx"
        torch.onnx.export(model, example, str(graph), input_names=["images"], output_names=names,
                          opset_version=opset, dynamo=False)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
        if [v.name for v in session.get_outputs()] != names:
            raise ValueError("Unexpected output order")
        checks = []
        for x in (example, example.flip(3)):
            reference = model(x)
            actual = session.run(names, {"images": x.numpy()})
            errors = {}
            for name, shape, ref, value in zip(names, shapes, reference, actual, strict=True):
                if tuple(ref.shape) != shape or value.shape != shape or not np.isfinite(value).all():
                    raise ValueError(f"Invalid tensor {name}")
                np.testing.assert_allclose(value, ref.numpy(), rtol=1e-3, atol=1e-3, equal_nan=False)
                errors[name] = float(np.max(np.abs(value - ref.numpy())))
            checks.append(errors)
        report = dict(weights=weights.name, checkpoint_sha256=PINS[weights.name], opset=opset,
                      model_sha256=hashlib.sha256(graph.read_bytes()).hexdigest(),
                      image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                      outputs=dict(zip(names, shapes)), max_abs_errors=checks)
        (Path(td) / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        Path(td).rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("weights", "image", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--opset", type=int, required=True, choices=(11, 17))
    torch.set_num_threads(1)
    export(**vars(parser.parse_args()))
