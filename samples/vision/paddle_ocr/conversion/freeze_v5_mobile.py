# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Freeze multilingual Ultralytics PP-OCRv5 recognition graphs and ordered dictionaries."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from samples.vision.paddle_ocr.conversion.freeze_v6_medium import SHAPE, digest
from samples.vision.paddle_ocr.conversion.preprocess_v3 import prepare

SOURCES = json.loads(Path(__file__).with_name("v5_sources.json").read_text())


def alphabet(character, classes):
    # Arabic and Latin contain repeated strings at distinct CTC indices.
    # Only LF separates entries. Preserve all duplicates and their positions.
    entries = character.split("\n")
    if not all(entries) or len(entries) + 2 != classes:
        raise ValueError("Character metadata does not match the CTC output")
    return ["blank", *entries, " "]


def freeze(source, crop, destination):
    import onnx
    import onnxruntime as ort
    import onnxslim

    language = source.name.split("_")[0]
    if language not in SOURCES or digest(source) != SOURCES[language]:
        raise ValueError("Unverified language checkpoint")
    if destination.exists():
        raise FileExistsError(destination)
    graph = onnx.load(source)
    metadata = {item.key: item.value for item in graph.metadata_props}
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    original = ort.InferenceSession(str(source), settings, providers=providers)
    output, = original.get_outputs()
    classes = output.shape[-1]
    tokens = alphabet(metadata["character"], classes)
    # These opset-7 assets omit initializer inputs, a layout introduced in IR 4.
    # Correct the container version without changing operator semantics.
    if graph.ir_version == 3 and len(graph.graph.input) == 1 and graph.graph.initializer:
        graph.ir_version = 4
    onnx.checker.check_model(graph)
    fixed = onnxslim.slim(graph, input_shapes=["x:1,3,48,320"])
    onnx.checker.check_model(fixed)
    with TemporaryDirectory(dir=destination.parent) as temp:
        work = Path(temp)
        model = work / "model.onnx"
        onnx.save(fixed, model)
        session = ort.InferenceSession(str(model), settings, providers=providers)
        if session.get_inputs()[0].shape != SHAPE or session.get_outputs()[0].shape != [1, 40, classes]:
            raise ValueError("Expected fixed BGR NCHW input and 40 CTC steps")
        errors = {}
        for case, tensor in (
            ("zero", np.zeros(SHAPE, np.float32)),
            ("random", np.random.default_rng(26).uniform(-1, 1, SHAPE).astype(np.float32)),
            ("word", prepare(cv2.imread(str(crop)), "rec")),
        ):
            before, = original.run(None, {"x": tensor})
            after, = session.run(None, {"x": tensor})
            if not np.isfinite(after).all():
                raise ValueError("Nonfinite CTC scores")
            np.testing.assert_allclose(after, before, atol=1e-5, rtol=1e-4)
            np.testing.assert_array_equal(after.argmax(-1), before.argmax(-1))
            errors[case] = float(np.abs(after - before).max())
        dictionary = work / "characters.txt"
        dictionary.write_bytes(metadata["character"].encode("utf-8"))
        report = dict(language=language, input_sha256=SOURCES[language], output_sha256=digest(model),
                      dictionary_sha256=digest(dictionary), crop_sha256=digest(crop), input=SHAPE,
                      output=[1, 40, len(tokens)], max_abs=errors, onnxruntime=ort.__version__,
                      onnxslim=onnxslim.__version__)
        (work / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
        destination.mkdir()
        for path in work.iterdir():
            path.rename(destination / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "crop", "destination"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    freeze(args.source, args.crop, args.destination)
