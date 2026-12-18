# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Freeze the Ultralytics PP-OCRv6 medium recognition asset for 48x320 crops."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

SOURCE = "b5f16087b9521f741b1045b66fa71a5c66af00ccb9c818e5946c7c6a5a4b0fb5"
DICTIONARY = "b5f2bfe2bdd9448429e3e82b51c789775d9b42f2403d082b00662eb77e401c5d"
SHAPE = [1, 3, 48, 320]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_labels(character, dictionary):
    if digest(dictionary) != DICTIONARY:
        raise ValueError("Unexpected PP-OCRv6 character dictionary")
    reference = dictionary.read_text(encoding="utf-8").rstrip("\n").split("\n")
    if len(reference) != 18708 or character.rstrip("\n").split("\n") != reference:
        raise ValueError("PP-OCRv6 character order mismatch")


def freeze(source, dictionary, crop, output):
    if digest(source) != SOURCE:
        raise ValueError("Expected the pinned PP-OCRv6_medium_rec.onnx asset")
    if output.exists():
        raise FileExistsError(output)
    import cv2
    import onnx
    import onnxruntime as ort
    import onnxslim

    from samples.vision.paddle_ocr.conversion.preprocess_v3 import prepare

    graph = onnx.load(source)
    metadata = {item.key: item.value for item in graph.metadata_props}
    check_labels(metadata["character"], dictionary)
    bgr = cv2.imread(str(crop))
    if bgr is None:
        raise ValueError("Supply a readable word crop")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    original = ort.InferenceSession(str(source), options, providers=providers)
    fixed = onnxslim.slim(graph, input_shapes=["x:1,3,48,320"])
    onnx.checker.check_model(fixed)
    with TemporaryDirectory(dir=output.parent) as folder:
        tmp = Path(folder)
        graph_path = tmp / "rec.onnx"
        onnx.save(fixed, graph_path)
        session = ort.InferenceSession(str(graph_path), options, providers=providers)
        if session.get_inputs()[0].shape != SHAPE:
            raise ValueError("Recognition input shape was not frozen")
        errors = {}
        for label, image in (
            ("zeros", np.zeros(SHAPE, np.float32)),
            ("seed11", np.random.default_rng(11).uniform(-1, 1, SHAPE).astype(np.float32)),
            ("crop", prepare(bgr, "rec")),
        ):
            expected, = original.run(None, {"x": image})
            actual, = session.run(None, {"x": image})
            if actual.shape != (1, 40, 18710) or not np.isfinite(actual).all():
                raise ValueError("Unexpected recognition output")
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)
            np.testing.assert_array_equal(actual.argmax(-1), expected.argmax(-1))
            errors[label] = float(np.abs(actual - expected).max())
        report = dict(input_sha256=SOURCE, dictionary_sha256=DICTIONARY,
                      output_sha256=digest(graph_path), crop_sha256=digest(crop),
                      input=SHAPE, output=list(actual.shape), max_abs=errors,
                      onnxruntime=ort.__version__, onnxslim=onnxslim.__version__)
        (tmp / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
        output.mkdir()
        for path in (graph_path, tmp / "verification.json"):
            path.rename(output / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--dictionary", required=True, type=Path)
    parser.add_argument("--crop", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    freeze(**vars(parser.parse_args()))
