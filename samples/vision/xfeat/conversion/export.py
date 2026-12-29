# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export the pinned XFeat CNN after grayscale instance normalization."""

import argparse
import json
from pathlib import Path
import numpy as np
from utils.py_utils.assets import sha256_file

COMMIT = "e92685f57f8318b18725c5c8c0bd28c7fe188d9a"
WEIGHTS = "0f5187fd7bedd26c7fe6acc9685444493a165a35ecc087b33c2db3627f3ea10b"
SOURCE = "d9a665f18fcea5eaf3e278925e1a92103afcba9051e05b2334f3daa29f411964"
OUTPUTS = ["feats", "keypoints", "reliability"]


def main():
    import torch
    import onnx
    import onnxruntime as ort

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--opset", type=int, choices=[11, 17], required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    src = a.upstream / "modules/model.py"
    weights = a.upstream / "weights/xfeat.pt"
    if sha256_file(src) != SOURCE or sha256_file(weights) != WEIGHTS:
        raise ValueError("Wrong upstream model or weights")
    import importlib.util

    spec = importlib.util.spec_from_file_location("upstream_model", src)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    net = module.XFeatModel().eval()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))

    class CNN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net
            self.register_buffer("gray", torch.full((1, 3, 1, 1), 1 / 3))
            self.register_buffer("cells", torch.eye(64).reshape(64, 1, 8, 8))

        def forward(self, image):
            f = torch.nn.functional
            x = f.conv2d(image, self.gray)
            n = self.net
            x2 = n.block2(n.block1(x) + n.skip1(x))
            x3 = n.block3(x2)
            x4 = n.block4(x3)
            x5 = n.block5(x4)

            def up(t):
                return f.interpolate(t, (60, 80), mode="bilinear", align_corners=False)

            feats = n.block_fusion(x3 + up(x4) + up(x5))
            return (
                feats,
                n.keypoint_head(f.conv2d(x, self.cells, stride=8)),
                n.heatmap_head(feats),
            )

    a.output_dir.mkdir(parents=True, exist_ok=True)
    path = a.output_dir / "model.onnx"
    raw = torch.rand(1, 3, 480, 640) * 255
    with torch.no_grad():
        expected = net(raw)
        x = net.norm(raw.mean(1, keepdim=True)).repeat(1, 3, 1, 1)
        torch.onnx.export(
            CNN().eval(),
            x,
            str(path),
            opset_version=a.opset,
            input_names=["image"],
            output_names=OUTPUTS,
            dynamo=False,
        )
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    for node in graph.graph.node:
        if node.op_type in {
            "Softmax",
            "LpNormalization",
            "TopK",
            "GridSample",
            "ReduceL2",
            "Sqrt",
            "ArgMax",
        }:
            raise ValueError(node.op_type)
    results = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(
        OUTPUTS, {"image": x.numpy()}
    )
    errors = {}
    tol = dict(atol=0.0002, rtol=0.0002)
    for name, ref, out in zip(OUTPUTS, expected, results):
        np.testing.assert_allclose(out, ref.numpy(), equal_nan=False, **tol)
        errors[name] = dict(
            shape=list(out.shape), max_abs=float(np.abs(out - ref.numpy()).max())
        )
    manifest = dict(
        commit=COMMIT,
        source=SOURCE,
        weights=WEIGHTS,
        opset=a.opset,
        onnx_sha256=sha256_file(path),
        comparison=errors,
        **tol,
    )
    (a.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
