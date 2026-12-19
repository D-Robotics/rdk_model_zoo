# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export pinned DataComp B/32 encoders, with image L2 normalization on the host."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnxruntime as ort
import torch

from samples.vision.clip.runtime.python.simple_tokenizer import PromptTokenizer

SOURCE = "ffd6ea9ca4cd53831eae55a60168eb5cf97ddbb8d53bed17d8bf063d42c1d8b1"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(features):
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if features.shape != (1, 512) or not np.isfinite(norms).all() or np.any(norms <= 0):
        raise ValueError("Invalid DataComp feature")
    return features / norms


@torch.no_grad()
def export(source, test_image, output, opset):
    if digest(source) != SOURCE or output.exists():
        raise ValueError("Expected the pinned DataComp B/32 source and a new output directory")
    torch.set_num_threads(1)
    model = torch.jit.load(str(source), map_location="cpu").eval().float()
    frame = cv2.imread(str(test_image))
    if frame is None:
        raise ValueError("Unreadable test image")
    rgb = cv2.cvtColor(cv2.resize(frame, (224, 224)), cv2.COLOR_BGR2RGB)
    images = [torch.from_numpy(rgb).permute(2, 0, 1).contiguous()[None].float() / 255,
              torch.rand(1, 3, 224, 224, generator=torch.Generator().manual_seed(26))]
    prompts = ["a diagram", "a dog", "a red car", "a photo of a bird"]
    tokens = [torch.from_numpy(x[None]) for x in PromptTokenizer()(prompts)]
    report = dict(source_sha256=SOURCE, image_sha256=digest(test_image), prompts=prompts)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    with TemporaryDirectory(dir=output.parent) as tmp:
        for role, module, inputs, reference, version in [
                ("image", model.visual, images, model.encode_image, opset),
                ("text", model, tokens, model, 17)]:
            path = Path(tmp) / (role + ".onnx")
            torch.onnx.export(module, inputs[0], str(path), input_names=[role],
                              output_names=["features"], opset_version=version, dynamo=False)
            session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            errors = []
            for x in inputs:
                expected = reference(x).numpy()
                raw, = session.run(None, {role: x.numpy()})
                actual = normalized(raw) if role == "image" else raw
                np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4, equal_nan=False)
                errors.append(float(np.max(np.abs(actual - expected))))
            report[role] = dict(sha256=digest(path), opset=version, max_abs=errors)
            print(role, report[role], flush=True)
            del session
        output.mkdir()
        for path in Path(tmp).iterdir():
            path.rename(output / path.name)
        (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source", "test-image", "output"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--opset", type=int, choices=(11, 17), default=17)
    export(**vars(parser.parse_args()))
