# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Validate an individual Ultralytics MobileCLIP TorchScript entry point."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from samples.vision.clip.evaluator.retrieval import digest
from samples.vision.clip.runtime.python.retrieval_images import PROFILES, image_tensor

SOURCES = json.loads(Path(__file__).with_name("mobileclip_sources.json").read_text())


def specification(name):
    if name not in SOURCES:
        raise ValueError("Unrecognized MobileCLIP source")
    if name in ("mobileclip_blt.ts", "mobileclip2_b.ts"):
        return name[:-3], "text", 512
    profile, role = name[:-3].rsplit("_", 1)
    return profile, role, PROFILES[profile][1]


def text_attention(g, query, key, value, embed, heads, in_w, in_b, out_w, out_b,
                   mask, need_weights, average_weights, mask_type):
    """Lower the pinned MobileCLIP2 S4/L14 text encoders' unmasked self-attention."""
    import torch
    from torch.onnx import symbolic_helper as helper

    width = helper._get_const(embed, "i", "embed")
    count = helper._get_const(heads, "i", "heads")
    if (query != key or query != value or (width, count) != (768, 12)
            or not helper._is_none(mask) or not helper._is_none(mask_type)
            or helper._get_const(need_weights, "b", "need_weights")):
        raise ValueError("Expected unmasked 12-head MobileCLIP2 self-attention")

    def constant(x):
        return g.op("Constant", value_t=torch.tensor(x))

    def linear(x, w, b):
        return g.op("Add", g.op("MatMul", x, g.op("Transpose", w, perm_i=[1, 0])), b)

    dim = width // count
    packed = linear(query, in_w, in_b)
    packed = g.op("Reshape", packed, constant([1, -1, 3, count, dim]))
    q, k, v = [g.op("Gather", packed, constant(i), axis_i=2) for i in range(3)]
    q = g.op("Mul", g.op("Transpose", q, perm_i=[0, 2, 1, 3]), constant(dim ** -.5))
    logits = g.op("MatMul", q, g.op("Transpose", k, perm_i=[0, 2, 3, 1]))
    weights = g.op("Softmax", logits, axis_i=-1)
    context = g.op("MatMul", weights, g.op("Transpose", v, perm_i=[0, 2, 1, 3]))
    joined = g.op("Reshape", g.op("Transpose", context, perm_i=[0, 2, 1, 3]),
                  constant([1, -1, width]))
    return linear(joined, out_w, out_b), None


def export_graph(model, sample, path, role, opset, packed_qkv):
    """Keep the rank of the pinned text encoder's packed attention projection."""
    import torch

    def unflatten(g, value, dim, sizes):
        from torch.onnx import symbolic_helper as helper
        axis = helper._get_const(dim, "i", "dim")
        parts = helper._unpack_list(sizes)
        if axis != -1 or len(parts) != 2 or helper._get_const(parts[0], "i", "parts") != 3:
            raise ValueError("Unexpected packed QKV projection")
        # ONNX zeros preserve the first two axes. Infer the per-projection width.
        shape = g.op("Constant", value_t=torch.tensor([0, 0, 3, -1], dtype=torch.long))
        return g.op("Reshape", value, shape)

    native = role == "text" and any(
        node.kind() == "aten::_native_multi_head_attention" for node in model.inlined_graph.nodes())
    if native:
        torch.onnx.register_custom_op_symbolic("aten::_native_multi_head_attention", text_attention, opset)
    if packed_qkv:
        torch.onnx.register_custom_op_symbolic("aten::unflatten", unflatten, opset)
    try:
        torch.onnx.export(model, sample, str(path), input_names=[role],
                          output_names=["features"], opset_version=opset, dynamo=False)
    finally:
        if native:
            torch.onnx.unregister_custom_op_symbolic("aten::_native_multi_head_attention", opset)
        if packed_qkv:
            torch.onnx.unregister_custom_op_symbolic("aten::unflatten", opset)


def export(source, output, image=None, opset=17):
    import onnxruntime as ort
    import torch

    profile, role, width = specification(source.name)
    if digest(source) != SOURCES[source.name] or output.exists():
        raise ValueError("Expected the pinned source and a new output directory")
    torch.set_num_threads(1)
    if role == "image":
        if image is None:
            raise ValueError("Supply --image for the image encoder")
        frame = cv2.imread(str(image))
        inputs = [image_tensor(frame, profile), image_tensor(cv2.flip(frame, 1), profile)]
    else:
        if opset != 17:
            raise ValueError("Use opset 17 for the CPU text encoder")
        from samples.vision.clip.runtime.python.simple_tokenizer import PromptTokenizer
        prompts = ["a diagram", "a photo of a dog", "a red car", "a photo of a bird"]
        inputs = [row[None] for row in PromptTokenizer()(prompts)]
    model = torch.jit.load(str(source), map_location="cpu").float().eval()
    with TemporaryDirectory(dir=output.parent) as temp, torch.no_grad():
        path = Path(temp) / (role + ".onnx")
        expected = [model(torch.from_numpy(x)).numpy() for x in inputs]
        export_graph(model, torch.from_numpy(inputs[0]), path, role, opset,
                     source.name == "mobileclip2_b.ts")
        del model
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        errors = []
        for x, ref in zip(inputs, expected):
            actual, = session.run(["features"], {role: x})
            if actual.shape != (1, width) or not np.isfinite(actual).all():
                raise ValueError("Invalid embedding")
            np.testing.assert_allclose(np.linalg.norm(actual), 1, atol=1e-5)
            np.testing.assert_allclose(actual, ref, atol=1e-4, rtol=1e-4, equal_nan=False)
            errors.append(float(np.abs(actual - ref).max()))
        report = dict(profile=profile, role=role, opset=opset, source_sha256=SOURCES[source.name],
                      input_shape=list(inputs[0].shape), width=width, sha256=digest(path), max_abs=errors)
        if role == "image":
            report["image_sha256"] = digest(image)
        else:
            report["prompts"] = prompts
        output.mkdir()
        path.rename(output / path.name)
        (output / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opset", choices=(11, 17), type=int, default=17)
    parser.add_argument("--image", type=Path)
    export(**vars(parser.parse_args()))
