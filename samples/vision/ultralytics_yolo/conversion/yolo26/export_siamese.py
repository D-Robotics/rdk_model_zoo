# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export the four historical YOLO26 stereo3ddet checkpoints, distinct from S3D."""
import argparse
import hashlib
import tempfile
from pathlib import Path
from types import MethodType

import onnx
import torch
from torch.nn import functional as F


WEIGHTS = {
    "n": "2f73851220c9a1ae897bba5875f19b5457a177d88c4e1edd4628a4bc2479d8df",
    "s": "3d3695570848266c5c26c20b6cf3ce7dff659b9e839ddd1a19a422fc7a98038f",
    "m": "5a33d7ce03e5d0f19c49047992c1620dc9d2fb47f0a77c59ca9547fc11066069",
    "l": "5bbff927409da82606b53524364736ae2c27bacfcdba03eb65d095616ecc5a39",
}
FIELDS = ("lr_distance", "dimensions", "orientation", "depth")


def correlations(module, pair):
    """Replace in-place disparity writes with slices and zero padding."""
    left, right = (F.normalize(x, dim=1) for x in pair)
    width = int(left.shape[-1])
    planes = []
    for shift in module.disparities:
        if shift >= width:
            planes.append(torch.zeros_like(left[:, :1]))
        else:
            dot = (left[..., shift:] * right[..., :width - shift]).sum(dim=1, keepdim=True)
            planes.append(F.pad(dot, (shift, 0)) if shift else dot)
    return module.refine(torch.cat(planes, dim=1))


class Pair(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, left, right):
        detection, aux = self.model(torch.cat((left, right), dim=1))
        return torch.cat((detection, *(aux[key] for key in FIELDS)), dim=1)


def load(source):
    from ultralytics.nn.modules.block import StereoCostVolume

    with source.open("rb") as stream:
        digest = hashlib.sha256(stream.read()).hexdigest()
        if digest not in WEIGHTS.values():
            raise ValueError("Expected an official YOLO26 stereo3ddet-siamese checkpoint")
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=False)
    model = (checkpoint["model"] or checkpoint["ema"]).float().eval()
    head = model.model[-1]
    volume, = (m for m in model.modules() if isinstance(m, StereoCostVolume))
    if not model._siamese or type(head).__name__ != "Stereo3DDetHeadYOLO11" or head.cv_ch != 64:
        raise ValueError("Invalid legacy stereo model")
    if head.nc != 3 or head.depth_dfl.bin_values.numel() != 16:
        raise ValueError("Expected three classes and 16 depth bins")
    return Pair(model).eval(), volume, digest


def export(source, output, opset):
    model, volume, digest = load(source)
    gen = torch.Generator().manual_seed(0)
    inputs = tuple(torch.rand(1, 3, 384, 1248, generator=gen) for _ in range(2))
    with torch.no_grad():
        reference = model(*inputs)
        volume.forward = MethodType(correlations, volume)
        torch.testing.assert_close(model(*inputs), reference)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        path = Path(folder) / "stereo.onnx"
        torch.onnx.export(model, inputs, str(path), input_names=["left_img", "right_img"],
                          output_names=["siamese_predictions"], opset_version=opset, dynamo=False)
        graph = onnx.load(path)
        signature = [(v.name, [d.dim_value for d in v.type.tensor_type.shape.dim])
                     for v in (*graph.graph.input, *graph.graph.output)]
        if signature != [("left_img", [1, 3, 384, 1248]), ("right_img", [1, 3, 384, 1248]),
                         ("siamese_predictions", [1, 14, 9828])]:
            raise ValueError(f"Invalid stereo signature {signature}")
        if any(node.op_type == "ScatterND" for node in graph.graph.node):
            raise ValueError("Unexpected scatter in stereo export")
        graph.metadata_props.add(key="siamese_checkpoint_sha256", value=digest)
        onnx.checker.check_model(graph)
        onnx.save(graph, path)
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opset", type=int, choices=(11, 17), required=True)
    args = parser.parse_args()
    export(args.source, args.output, args.opset)
