# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Extract stride-8 logits from an Ultralytics YOLO26 semantic ONNX export."""

import argparse
import tempfile
from pathlib import Path

import hashlib
import shutil

if __package__:
    from .batch_flex import adapt_calibration_batch8
else:
    from batch_flex import adapt_calibration_batch8


def extract_logits(source: Path, output: Path) -> None:
    """Keep the classifier and move half-pixel upsampling and argmax to the host."""
    import onnx
    from onnx import helper, shape_inference, utils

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
        if op == "ArgMax" and (
            attrs.get("axis", 0) != 1 or attrs.get("select_last_index", 0)
        ):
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

    logits = next((value for value in graph.value_info if value.name == name), None)
    if logits is None:
        raise ValueError("Missing classifier shape")
    dims = shape(logits)
    if dims != (1, 150, 80, 80):
        raise ValueError(f"Unexpected semantic classifier shape {dims}")
    height, width = dims[2] * 8, dims[3] * 8
    if shape(graph.input[0]) != (1, 3, height, width) or shape(graph.output[0]) != (
        1,
        height,
        width,
    ):
        raise ValueError("Expected static NCHW input and stride-8 classifier")
    extracted = utils.Extractor(model).extract_model([graph.input[0].name], [name])
    del extracted.metadata_props[:]
    extracted.metadata_props.extend(model.metadata_props)
    onnx.checker.check_model(extracted)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        path = Path(work) / "logits.onnx"
        onnx.save(extracted, path)
        adapt_calibration_batch8(path, "sem")
        path.replace(output)


def main():
    """Export a verified local checkpoint without overwriting its sibling graph."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--opset", type=int, choices=(11, 17), required=True)
    a = p.parse_args()
    if a.weights.resolve() == a.output.resolve() or a.output.suffix != ".onnx":
        p.error("Expected a separate ONNX destination")
    if a.output.exists() or a.output.is_symlink():
        p.error(f"Output already exists: {a.output}")
    try:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=a.output.parent):
            pass
    except OSError as exc:
        p.error(f"Cannot write output directory: {exc}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / a.weights.name
        shutil.copyfile(a.weights, path)
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
        if digest.hexdigest() != a.sha256.lower():
            p.error("Checkpoint SHA-256 mismatch")
        from ultralytics import YOLO

        source = YOLO(str(path)).export(
            format="onnx",
            opset=a.opset,
            imgsz=640,
            batch=1,
            dynamic=False,
            simplify=False,
            device="cpu",
        )
        extract_logits(Path(source), a.output)


if __name__ == "__main__":
    main()
