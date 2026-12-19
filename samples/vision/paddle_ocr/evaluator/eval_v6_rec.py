# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate PP-OCRv6 medium or English PP-OCRv5 mobile recognition on all IIIT5K test words."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from samples.vision.paddle_ocr.conversion.freeze_v6_medium import DICTIONARY, digest
from samples.vision.paddle_ocr.conversion.preprocess_v3 import prepare
from samples.vision.paddle_ocr.runtime.python.ocr import ctc_greedy_decode

TEST_SHA = "21703fb3ec4405e55dd3704a00e4c75d129c79eead193eadf00926652badd585"


def predictor(model, backend):
    if backend == "onnx":
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        engine = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
        if len(engine.get_outputs()) != 1 or engine.get_inputs()[0].shape != [1, 3, 48, 320]:
            raise ValueError("Expected a fixed 48x320 recognition graph")
        return lambda tensor: engine.run(None, {"x": tensor})[0]

    from utils.py_utils.platforms import require_execution_target
    require_execution_target(backend)
    from hbm_runtime import HB_HBMRuntime
    runtime = HB_HBMRuntime(str(model))
    name, = runtime.model_names

    def predict(tensor):
        result = runtime.run({name: {"x": tensor}})
        output, = result.get(name, result).values()
        return output

    return predict


VOCABULARIES = {
    "v6-medium": (DICTIONARY, 18710),
    "v5-en": ("10216713ba5f7a7d0bad625079395b7e8ac96901f4fa44d762d1222af097d52c", 438),
}


def recognition_scores(output, classes, backend):
    scores = np.asarray(output)
    # Bayes-E stores this rank-three graph output with a trailing unit axis.
    if backend == "x5" and scores.shape == (1, 40, classes, 1):
        scores = scores[..., 0]
    if scores.shape != (1, 40, classes):
        raise ValueError(f"Unexpected output shape {scores.shape}")
    return scores


def evaluate(model, data, dictionary, output, backend, variant="v6-medium"):
    dictionary_sha, classes = VOCABULARIES[variant]
    if digest(data / "test.json") != TEST_SHA or digest(dictionary) != dictionary_sha:
        raise ValueError("Unverified IIIT5K test manifest or recognition vocabulary")
    tokens = ["blank", *dictionary.read_text(encoding="utf-8").splitlines(), " "]
    rows = json.loads((data / "test.json").read_text(encoding="utf-8"))
    if len(rows) != 3000 or len(tokens) != classes:
        raise ValueError("Incomplete split or vocabulary")
    predict = predictor(model, backend)
    output.mkdir(parents=True, exist_ok=False)
    exact = folded = 0
    inputs = hashlib.sha256()
    with (output / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for i, (name, expected, sha) in enumerate(rows, 1):
            raw = (data / "test" / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError(f"Corrupt test image {name}")
            tensor = prepare(cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), "rec")
            inputs.update(tensor.tobytes())
            scores = recognition_scores(predict(tensor), classes, backend)
            text = ctc_greedy_decode(scores, tokens)
            exact += text == expected
            folded += text.casefold() == expected.casefold()
            stream.write(json.dumps([name, text], ensure_ascii=False) + "\n")
            if i % 100 == 0:
                print(f"{i}/{len(rows)}", flush=True)
    metrics = dict(dataset="IIIT5K", split="test", images=len(rows), backend=backend,
                   model_sha256=digest(model), dataset_sha256=TEST_SHA, dictionary_sha256=dictionary_sha,
                   tensor_sha256=inputs.hexdigest(), exact_accuracy=exact / len(rows),
                   casefold_accuracy=folded / len(rows))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "dictionary", "data", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--backend", choices=("onnx", "x5", "s100", "s100p", "s600"), default="onnx")
    parser.add_argument("--variant", choices=VOCABULARIES, default="v6-medium")
    evaluate(**vars(parser.parse_args()))
