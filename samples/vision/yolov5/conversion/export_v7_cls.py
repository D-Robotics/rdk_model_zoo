# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export the official YOLOv5 v7.0 ImageNet classifiers in a dedicated process."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

COMMIT = "915bbf294bb74c859f0b41f1c23bc395014ea679"
CHECKPOINTS = {
    "yolov5l-cls.pt": "629a14d447589a5d57e9e980d7c003b4234f25e0f215acc67c1600e61bceb8d7",
    "yolov5m-cls.pt": "dbfdf14826b47fd45b178f652048339d83dc437d93a893f5dfbea6729578794d",
    "yolov5n-cls.pt": "77b15f65325b37c24e616cbe0e5349d63c35508607458b9f2bcb03875ab75f33",
    "yolov5s-cls.pt": "53ebfe1c19d60bea82c821b93b52bf58d81d5a06b693668e516fd8d44769881e",
    "yolov5x-cls.pt": "d1786d2a292db7141c5026726042783b737803ca947f61bdb0166e1b03ebf157",
}


def verify_source(source, weights):
    sha = hashlib.sha256(weights.read_bytes()).hexdigest()
    if sha != CHECKPOINTS.get(weights.name):
        raise ValueError("Expected the original v7.0 classification file and digest")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain"):
        raise ValueError("Use a clean YOLOv5 v7.0 source checkout")
    return sha


def export(source, weights, image, output):
    digest = verify_source(source, weights)
    os.environ["YOLOv5_AUTOINSTALL"] = "false"
    sys.path.insert(0, str(source.resolve()))
    import onnxruntime as ort
    import torch
    from utils.augmentations import classify_transforms

    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False
    payload = torch.load(weights, map_location="cpu", weights_only=False)
    model = (payload.get("ema") or payload["model"]).float().eval()
    if model.model[-1].linear.out_features != 1000:
        raise ValueError("Expected 1000 ImageNet classes")
    transform = classify_transforms(224)
    rng = np.random.default_rng(7)
    cases = []
    with torch.no_grad():
        for frame in (cv2.imread(str(image)), rng.integers(0, 256, (319, 257, 3), np.uint8)):
            if frame is None:
                raise ValueError("Cannot read the reference image")
            h, w = frame.shape[:2]
            side = min(h, w)
            y, x = (h - side) // 2, (w - side) // 2
            crop = cv2.resize(frame[y:y+side, x:x+side], (224, 224), interpolation=cv2.INTER_LINEAR)
            rgb = torch.from_numpy(crop[:, :, ::-1].copy()).permute(2, 0, 1).float()[None] / 255
            cases.append((rgb, model(transform(frame)[None])))
        # The mapper supplies RGB / 255. A fixed 1x1 convolution applies the
        # ImageNet channel normalization without changing the NV12 interface.
        norm = torch.nn.Conv2d(3, 3, 1)
        std = torch.tensor([.229, .224, .225])
        norm.weight.copy_(torch.diag(1 / std).reshape(3, 3, 1, 1))
        norm.bias.copy_(-torch.tensor([.485, .456, .406]) / std)
        graph = torch.nn.Sequential(norm, model).eval()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        manifest = dict(weights=weights.name, checkpoint_sha256=digest, source=COMMIT, graphs={})
        with TemporaryDirectory(dir=output.parent) as tmp:
            for opset in (11, 17):
                path = Path(tmp) / f"{weights.stem}-{opset}.onnx"
                torch.onnx.export(graph, cases[0][0], str(path), input_names=["images"],
                                  output_names=["logits"], opset_version=opset, dynamo=False)
                session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
                errors = []
                for pixels, expected in cases:
                    actual, = session.run(None, {"images": pixels.numpy()})
                    if actual.shape != (1, 1000) or not np.isfinite(actual).all():
                        raise ValueError("Invalid classification output")
                    np.testing.assert_allclose(actual, expected.numpy(), atol=1e-4, rtol=1e-4)
                    np.testing.assert_array_equal(np.argsort(-actual)[:, :5], expected.topk(5).indices.numpy())
                    errors.append(float(np.max(np.abs(actual - expected.numpy()))))
                manifest["graphs"][str(opset)] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                                       maximum_logit_errors=errors)
            output.mkdir()
            for graph_path in Path(tmp).glob("*.onnx"):
                graph_path.replace(output / graph_path.name)
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "weights", "image", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    export(**vars(parser.parse_args()))
