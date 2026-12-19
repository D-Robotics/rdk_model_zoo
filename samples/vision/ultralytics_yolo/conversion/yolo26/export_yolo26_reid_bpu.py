# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Freeze YOLO26-ReID input size and verify the host L2 normalization boundary."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import onnxslim


def export(source, destination):
    if source.resolve() == destination.resolve():
        raise ValueError("Output must differ from source")
    model = onnx.load(source)
    image, = model.graph.input
    embedding, = model.graph.output
    dims = image.type.tensor_type.shape.dim
    if len(dims) != 4 or dims[1].dim_value != 3:
        raise ValueError("Expected NCHW RGB images")
    for dim, size in zip(dims, (1, 3, 448, 448)):
        if dim.dim_value not in (0, size):
            raise ValueError("Incompatible static input dimension")
        dim.dim_value = size
    producers = {name: node for node in model.graph.node for name in node.output}
    div = producers[embedding.name]
    if div.op_type != "Div" or producers[div.input[0]].op_type != "BatchNormalization":
        raise ValueError("Expected normalized batch-normalization embeddings")
    del model.graph.value_info[:]
    inferred = onnx.shape_inference.infer_shapes(model)
    cut = onnx.utils.Extractor(inferred).extract_model([image.name], [div.input[0]])
    cut = onnxslim.slim(cut)
    onnx.checker.check_model(cut)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    sessions = [ort.InferenceSession(item, opts, providers=["CPUExecutionProvider"])
                for item in (str(source), cut.SerializeToString())]
    for seed in range(3):
        crop = np.random.default_rng(seed).random((1, 3, 448, 448), dtype=np.float32)
        reference, raw = [session.run(None, {image.name: crop})[0] for session in sessions]
        if raw.shape != (1, 512) or not np.isfinite(raw).all():
            raise ValueError("Expected one finite 512-dimensional feature")
        normalized = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)
        np.testing.assert_allclose(normalized, reference, atol=1e-5, rtol=1e-4, equal_nan=False)
        print(f"seed={seed} max_abs={np.abs(normalized - reference).max():.8g}")
    onnx.save(cut, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output)
