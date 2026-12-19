# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Extract stride-8 logits from an Ultralytics YOLO26 semantic ONNX export."""

import argparse
import tempfile
from pathlib import Path

import onnx
from onnx import helper, shape_inference, utils

if __package__:
    from .batch_flex import adapt_calibration_batch8
else:
    from batch_flex import adapt_calibration_batch8


def extract_logits(source: Path, output: Path) -> None:
    """Keep the classifier and move half-pixel upsampling and argmax to the host."""
    if source.resolve() == output.resolve():
        raise ValueError("Use a separate destination for the BPU graph")
    model = shape_inference.infer_shapes(onnx.load(source))
    graph = model.graph
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("Expected one image input and one class map")
    producers = {name: node for node in graph.node for name in node.output}
    name = graph.output[0].name
    for op in ("Cast", "ArgMax", "Resize"):
        node = producers.get(name)
        if node is None or node.op_type != op:
            raise ValueError(f"Expected {op} before {name}")
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if op == "ArgMax" and (attrs.get("axis", 0) != 1 or attrs.get("select_last_index", 0)):
            raise ValueError("Expected first-index channel argmax")
        if op == "Resize" and (
            attrs.get("mode") != b"linear"
            or attrs.get("coordinate_transformation_mode", b"half_pixel")
            not in (b"half_pixel", b"pytorch_half_pixel")
        ):
            raise ValueError("Expected bilinear half-pixel resize")
        name = node.input[0]

    def shape(value):
        return tuple(dim.dim_value for dim in value.type.tensor_type.shape.dim)

    logits = next(value for value in graph.value_info if value.name == name)
    dims = shape(logits)
    if len(dims) != 4 or dims[0] != 1 or dims[1] not in (19, 150) or min(dims) < 1:
        raise ValueError(f"Unexpected semantic classifier shape {dims}")
    height, width = dims[2] * 8, dims[3] * 8
    if shape(graph.input[0]) != (1, 3, height, width) or shape(graph.output[0]) != (1, height, width):
        raise ValueError("Expected static NCHW input and stride-8 classifier")
    extracted = utils.Extractor(model).extract_model([graph.input[0].name], [name])
    extracted.metadata_props.extend(model.metadata_props)
    onnx.checker.check_model(extracted)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        path = Path(work) / "logits.onnx"
        onnx.save(extracted, path)
        adapt_calibration_batch8(path, "sem")
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    extract_logits(args.source, args.output)
