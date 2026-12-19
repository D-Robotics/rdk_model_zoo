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


def image_attention(g, query, key, value, mask, dropout, causal, scale=None, gqa=None):
    """Express the pinned image encoders' unmasked B,H,N,D attention in opset 11."""
    import torch
    from torch.onnx import symbolic_helper as helper

    if (not helper._is_none(mask) or helper._get_const(dropout, "f", "dropout") != 0
            or helper._get_const(causal, "b", "causal")
            or (scale is not None and not helper._is_none(scale))
            or (gqa is not None and helper._get_const(gqa, "b", "gqa"))):
        raise ValueError("Expected unmasked MobileCLIP2 image attention with default scale")
    if any(helper._get_tensor_rank(x) != 4 for x in (query, key, value)):
        raise ValueError("Expected four-dimensional attention tensors")
    width = helper._get_tensor_dim_size(query, -1)
    if width is None:
        index = g.op("Constant", value_t=torch.tensor(-1, dtype=torch.long))
        width = g.op("Gather", g.op("Shape", query), index, axis_i=0)
        factor = g.op("Reciprocal", g.op("Sqrt", g.op("Cast", width, to_i=1)))
    else:
        factor = g.op("Constant", value_t=torch.tensor(width ** -0.5, dtype=torch.float32))
    logits = g.op("MatMul", g.op("Mul", query, factor),
                  g.op("Transpose", key, perm_i=[0, 1, 3, 2]))
    return g.op("MatMul", g.op("Softmax", logits, axis_i=-1), value)


def export_graph(model, sample, path, role, opset, packed_qkv):
    """Lower attention for the pinned image and text encoder graphs."""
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
    lower_image = role == "image" and opset == 11
    if lower_image:
        torch.onnx.register_custom_op_symbolic("aten::scaled_dot_product_attention", image_attention, opset)
    if native:
        torch.onnx.register_custom_op_symbolic("aten::_native_multi_head_attention", text_attention, opset)
    if packed_qkv:
        torch.onnx.register_custom_op_symbolic("aten::unflatten", unflatten, opset)
    try:
        torch.onnx.export(model, sample, str(path), input_names=[role],
                          output_names=["features"], opset_version=opset, dynamo=False)
    finally:
        if lower_image:
            torch.onnx.unregister_custom_op_symbolic("aten::scaled_dot_product_attention", opset)
        if native:
            torch.onnx.unregister_custom_op_symbolic("aten::_native_multi_head_attention", opset)
        if packed_qkv:
            torch.onnx.unregister_custom_op_symbolic("aten::unflatten", opset)


MC2B_CHECKPOINT = "144b1344f5f01f08af8be1077f0db5eec95bf0fd1e349c1e9ca6102724448486"


def image_source(name, blt_image, mc2b_checkpoint):
    if mc2b_checkpoint is not None:
        if blt_image or name != "mobileclip2_b.ts":
            raise ValueError("--mc2b-checkpoint requires mobileclip2_b.ts alone")
        if digest(mc2b_checkpoint) != MC2B_CHECKPOINT:
            raise ValueError("Unexpected Apple MobileCLIP2-B checkpoint")
        return True
    if blt_image and name != "mobileclip_blt.ts":
        raise ValueError("--blt-image requires mobileclip_blt.ts")
    return blt_image


def paired_encoder(script, checkpoint):
    """Verify the text branch before exporting the corresponding image encoder."""
    import mobileclip
    import torch
    from samples.vision.clip.runtime.python.simple_tokenizer import PromptTokenizer

    full, _, _ = mobileclip.create_model_and_transforms("mobileclip_b", reparameterize=False)
    if checkpoint is None:
        full.load_state_dict(script.state_dict(), strict=True)
    else:
        from mobileclip.modules.common.mobileone import reparameterize_model
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        full.load_state_dict(state, strict=True)
        del state
        full = reparameterize_model(full.eval())
    full.eval()
    tokens = torch.from_numpy(PromptTokenizer()(["a diagram", "a photo of a dog", "a red car", "a photo of a bird"]))
    with torch.no_grad():
        reference = torch.cat([script(row[None]) for row in tokens])
        torch.testing.assert_close(full.encode_text(tokens, normalize=True), reference, rtol=1e-4, atol=1e-4)

    class ImageEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = full.image_encoder

        def forward(self, pixels):
            return torch.nn.functional.normalize(self.encoder(pixels), dim=-1)

    return ImageEncoder().eval()


def export(source, output, image=None, opset=17, blt_image=False, mc2b_checkpoint=None):
    import onnxruntime as ort
    import torch

    profile, role, width = specification(source.name)
    if digest(source) != SOURCES[source.name] or output.exists():
        raise ValueError("Expected the pinned source and a new output directory")
    paired = image_source(source.name, blt_image, mc2b_checkpoint)
    if paired:
        role = "image"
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
    if paired:
        model = paired_encoder(model, mc2b_checkpoint)
    with TemporaryDirectory(dir=output.parent) as temp, torch.no_grad():
        path = Path(temp) / (role + ".onnx")
        expected = [model(torch.from_numpy(x)).numpy() for x in inputs]
        export_graph(model, torch.from_numpy(inputs[0]), path, role, opset,
                     role == "text" and source.name == "mobileclip2_b.ts")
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
            if mc2b_checkpoint is not None:
                report["image_checkpoint_sha256"] = MC2B_CHECKPOINT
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
    parser.add_argument("--blt-image", action="store_true", help="Export the embedded MobileCLIP-BLT image encoder")
    parser.add_argument("--mc2b-checkpoint", type=Path, help="Apple MobileCLIP2-B image and text checkpoint")
    export(**vars(parser.parse_args()))
