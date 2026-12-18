# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Prepare a PP-OCRv6 graph for greedy CTC, avoiding the terminal quantized Softmax."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def validate_head(graph):
    """Only accept the audited single-output, 40-step PP-OCRv6 recognition head."""
    if len(graph.output) != 1 or not graph.node:
        raise ValueError("Expected one recognition output")
    output = graph.output[0]
    dims = [d.dim_value for d in output.type.tensor_type.shape.dim]
    op = graph.node[-1]
    axis = next((a.i for a in op.attribute if a.name == "axis"), None)
    if (dims != [1, 40, 18710] or output.type.tensor_type.elem_type != 1
            or op.op_type != "Softmax" or op.domain not in ("", "ai.onnx")
            or axis not in (2, -1) or len(op.input) != 1 or list(op.output) != [output.name]):
        raise ValueError("Expected terminal class-axis Softmax on 1x40x18710 float scores")


def strip_softmax(model):
    import onnx

    graph = model.graph
    validate_head(graph)
    graph.output[0].name = graph.node[-1].input[0]
    del graph.node[-1]
    onnx.checker.check_model(model)
    return model


def convert(source, calibration, output):
    import onnx
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    original = source.read_bytes()
    revised = strip_softmax(onnx.load_model_from_string(original)).SerializeToString()
    sessions = [ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
                for data in (original, revised)]
    files = sorted(calibration.glob("*.npy"))
    if not files:
        raise ValueError("No calibration tensors")
    checks = []
    for path in files:
        x = np.load(path, allow_pickle=False)
        if x.dtype != np.float32 or x.shape != (1, 3, 48, 320) or not np.isfinite(x).all():
            raise ValueError(f"Invalid calibration input {path.name}")
        probs, logits = [s.run(None, {s.get_inputs()[0].name: x})[0] for s in sessions]
        if not np.isfinite(logits).all() or not np.isfinite(probs).all():
            raise ValueError("Non-finite recognition output")
        np.testing.assert_array_equal(logits.argmax(-1), probs.argmax(-1))
        restored = np.exp(logits - logits.max(-1, keepdims=True))
        restored /= restored.sum(-1, keepdims=True)
        np.testing.assert_allclose(restored, probs, rtol=1e-4, atol=1e-5)
        checks.append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           max_error=float(np.abs(restored - probs).max())))
    output.mkdir(parents=True, exist_ok=False)
    (output / "model.onnx").write_bytes(revised)
    report = dict(source_sha256=hashlib.sha256(original).hexdigest(),
                  model_sha256=hashlib.sha256(revised).hexdigest(), checks=checks)
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "calibration", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    convert(**vars(parser.parse_args()))
