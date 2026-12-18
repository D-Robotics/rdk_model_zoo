# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Freeze PP-LCNet and evaluate paired upright/rotated IIIT5K crops."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from samples.vision.paddle_ocr.conversion.freeze_v6_medium import digest
from samples.vision.paddle_ocr.evaluator.eval_v6_rec import TEST_SHA, predictor

SOURCE = "282381754180a1349695cf39a7c7773ffafbe8a09eddebd8fdda515792a7e502"
TRAIN_SHA = "5a9306d890a5ea1fa6a298b7ba77deb7d130235850d96d5f6bae4c3d8d9e0e18"


def prepare(bgr):
    rgb = cv2.resize(bgr, (160, 80), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
    rgb = rgb.astype(np.float32) / 255
    rgb -= np.array([.485, .456, .406], np.float32)
    rgb /= np.array([.229, .224, .225], np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])


def pairs(data, split):
    expected, count = {"train": (TRAIN_SHA, 2000), "test": (TEST_SHA, 3000)}[split]
    manifest = data / (split + ".json")
    if digest(manifest) != expected:
        raise ValueError("Unexpected IIIT5K manifest")
    rows = json.loads(manifest.read_text())
    if len(rows) != count:
        raise ValueError("Incomplete IIIT5K split")
    for name, _, sha in rows[:50] if split == "train" else rows:
        raw = (data / split / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(name)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        yield name, 0, prepare(image)
        yield name, 1, prepare(cv2.rotate(image, cv2.ROTATE_180))


def session(model):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    engine = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
    return lambda x: engine.run(None, {"x": x})[0]


def freeze(model, data, output):
    import onnx
    import onnxslim
    from onnx import helper

    if digest(model) != SOURCE:
        raise ValueError("Unexpected PP-LCNet source")
    output.mkdir(parents=True, exist_ok=False)
    graph = onnxslim.slim(str(model), input_shapes=["x:1,3,80,160"])
    assert graph.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 1
    onnx.save(graph, output / "model.onnx")
    nodes = []
    for i, node in enumerate(graph.graph.node):
        if node.op_type == "HardSwish":
            gate = f"orientation_gate_{i}"
            nodes.append(helper.make_node("HardSigmoid", list(node.input), [gate], alpha=1/6, beta=.5))
            nodes.append(helper.make_node("Mul", [node.input[0], gate], list(node.output)))
        else:
            if node.op_type == "Reshape":
                if any(a.name != "allowzero" or a.i != 0 for a in node.attribute):
                    raise ValueError("Unsupported Reshape semantics")
                del node.attribute[:]
            if node.op_type == "Softmax":
                del node.attribute[:]
                node.attribute.append(helper.make_attribute("axis", 1))
            nodes.append(node)
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    graph.opset_import[0].version = 11
    onnx.checker.check_model(graph, full_check=True)
    onnx.save(graph, output / "ori-x5.onnx")
    ref = session(model)
    engines = {k: session(output / k) for k in ("model.onnx", "ori-x5.onnx")}
    error = dict.fromkeys(engines, 0.)
    cal = output / "calibration"
    cal.mkdir()
    for i, (_, _, tensor) in enumerate(pairs(data, "train")):
        np.save(cal / f"{i:03}.npy", tensor)
        scores = ref(tensor)
        for name, predict in engines.items():
            actual = predict(tensor)
            np.testing.assert_allclose(actual, scores, atol=1e-5, rtol=1e-5)
            if actual.argmax() != scores.argmax():
                raise ValueError("Orientation changed")
            error[name] = max(error[name], float(abs(actual - scores).max()))
    return dict(source=SOURCE, train=TRAIN_SHA, calibration=i+1, max_abs=error,
                hashes={k: digest(output / k) for k in engines})


def evaluate(model, data, output, backend):
    predict = session(model) if backend == "onnx" else predictor(model, backend)
    output.mkdir(parents=True, exist_ok=False)
    inputs = hashlib.sha256()
    correct = [0, 0]
    with (output / "predictions.jsonl").open("x") as stream:
        for name, label, tensor in pairs(data, "test"):
            inputs.update(tensor.tobytes())
            scores = np.asarray(predict(tensor))
            if scores.shape != (1, 2) or not np.isfinite(scores).all():
                raise ValueError("Invalid orientation scores")
            index = int(scores.argmax())
            correct[label] += int(index == label)
            stream.write(json.dumps([name, label, index]) + "\n")
    return dict(dataset="IIIT5K paired orientation", split="test", images=6000, backend=backend,
                dataset_sha256=TEST_SHA, tensor_sha256=inputs.hexdigest(), model_sha256=digest(model),
                upright_accuracy=correct[0]/3000, rotated_accuracy=correct[1]/3000,
                accuracy=sum(correct)/6000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "evaluate"])
    for key in ("model", "data", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--backend", choices=["onnx", "x5", "s100", "s100p", "s600"], default="onnx")
    args = parser.parse_args()
    if args.action == "freeze":
        result = freeze(args.model, args.data, args.output)
    else:
        result = evaluate(args.model, args.data, args.output, args.backend)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
