# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Cache one image embedding and apply independent XYXY box prompts."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .prompts import normalized, prepare, prompt, restore, select


SHAPES = {"embedding": (1, 256, 64, 64), "high_4": (1, 32, 256, 256), "high_8": (1, 64, 128, 128)}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checked_features(names, values):
    result = {}
    for name, value in zip(names, values, strict=True):
        if value.shape != SHAPES[name] or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Invalid {name} feature map")
        result[name] = value
    return result


class BoxPipeline:
    def __init__(self, directory, *, target="onnx", compiled=None):
        import onnxruntime as ort
        directory = Path(directory)
        self.metadata = json.loads((directory / "manifest.json").read_text())
        self.sam2 = self.metadata["variant"].startswith("sam2")
        self.names = ["embedding", "high_4", "high_8"] if self.sam2 else ["embedding"]
        if self.metadata["features"] != self.names or self.metadata["sam2"] != self.sam2:
            raise ValueError("Unexpected feature mapping")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1

        def session(stage):
            path = directory / (stage + ".onnx")
            if sha(path) != self.metadata[stage + "_sha256"]:
                raise ValueError(f"Wrong {stage} graph")
            return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

        if target == "onnx":
            if compiled is not None:
                raise ValueError("Compiled encoders need a board target")
            self.encoder = session("encoder")
            self.digest = self.metadata["encoder_sha256"]
        else:
            if target not in ("x5", "s100", "s100p", "s600") or compiled is None:
                raise ValueError("Supply a compiled encoder and target board")
            if self.metadata["opset"] != (11 if target == "x5" else 17):
                raise ValueError("Wrong decoder export for target")
            self.digest = sha(Path(compiled))
            self.encoder = BoardEncoder(compiled, target, self.names)
        self.target = target
        self.decoder = session("decoder")

    def encode(self, image):
        tensor = normalized(prepare(image))
        if self.target == "onnx":
            features = self.encoder.run(self.names, {"image": tensor})
        else:
            features = self.encoder.infer(tensor)
        return checked_features(self.names, features), image.shape[:2]

    def decode(self, encoded, box):
        features, shape = encoded
        inputs = dict(features, box=prompt(box, shape))
        logits, quality, index = select(*self.decoder.run(["masks", "scores"], inputs), self.sam2)
        return restore(logits, shape), quality, index


def bind_features(meta, names):
    if len(meta.input_names) != 1 or len(meta.output_names) != len(names):
        raise ValueError("Unexpected encoder tensor count")
    source = meta.input_names[0]
    if meta.input_shapes[source] != (1, 3, 1024, 1024) or meta.input_dtypes[source] != "float32":
        raise ValueError("Expected normalized F32 NCHW encoder input")
    bound = []
    for name in names:
        matches = [key for key in meta.output_names if meta.output_shapes[key] == SHAPES[name]
                   and meta.output_dtypes[key] == "float32"]
        if len(matches) != 1:
            raise ValueError(f"Expected one F32 NCHW feature for {name}")
        bound.append(matches[0])
    return source, bound


class BoardEncoder:
    def __init__(self, path, target, names):
        from utils.py_utils.runtime import RuntimeSession
        from utils.py_utils.runtime_meta import RuntimeMetadata
        self.session = RuntimeSession(path, target=target)
        self.session.load()
        self.meta = RuntimeMetadata.from_runtime(self.session.runtime)
        self.source, self.outputs = bind_features(self.meta, names)

    def infer(self, tensor):
        name = self.meta.model_name
        result = self.session.run({name: {self.source: tensor}})[name]
        return [np.array(result[key], copy=True) for key in self.outputs]
