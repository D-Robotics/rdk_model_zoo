"""Lower the pinned MediaPipe float16 graphs to static FP32 NCHW ONNX."""

import argparse
import json
from pathlib import Path
import urllib.request
import zipfile

import numpy as np
import onnx
from onnx import helper as h, numpy_helper
import onnxruntime as ort
import tflite
from tflite_runtime.interpreter import Interpreter

from utils.py_utils.assets import sha256_file

URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
TASK_HASH = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
MODELS = {
    "palm": (
        "hand_detector.tflite",
        "945f713bc23570bd4ed60f848c401dc8eaf95713183d43ba14cf12e467d27a7d",
        ["regressors", "classificators"],
    ),
    "landmark": (
        "hand_landmarks_detector.tflite",
        "6acda74af3fbf40e68265c20c7394b2bad81a16a481dcd79ad7a081887c3d6b9",
        ["landmarks", "hand_flag", "handedness"],
    ),
}


def lower(path, names, version):
    """Convert only the two hash-checked graphs. Fold dequantization and static geometry."""
    model = tflite.Model.GetRootAsModel(path.read_bytes(), 0)
    g = model.Subgraphs(0)

    def shape(i):
        return g.Tensors(i).ShapeAsNumpy().tolist()

    def value(i):
        return (
            np.frombuffer(
                model.Buffers(g.Tensors(i).Buffer()).DataAsNumpy(), np.float16
            )
            .astype(np.float32)
            .reshape(shape(i))
        )

    nodes, weights = [], []

    def const(array):
        name = f"constant_{len(weights)}"
        weights.append(numpy_helper.from_array(np.asarray(array), name))
        return name

    def emit(kind, args, out, **attrs):
        nodes.append(h.make_node(kind, args, [out], name=out, **attrs))
        return out

    outputs = dict(zip(g.OutputsAsNumpy(), names))
    tensors = {g.Inputs(0): "image", **outputs}
    codes = {
        v: k for k, v in vars(tflite.BuiltinOperator).items() if isinstance(v, int)
    }
    options = {
        v: k for k, v in vars(tflite.BuiltinOptions).items() if isinstance(v, int)
    }
    for index in range(g.OperatorsLength()):
        op = g.Operators(index)
        kind = codes[model.OperatorCodes(op.OpcodeIndex()).BuiltinCode()]
        inputs = op.InputsAsNumpy()
        i = inputs[0]
        j = op.Outputs(0)
        out = tensors.setdefault(j, f"tensor_{j}")
        if kind == "DEQUANTIZE":
            tensors[j] = value(i)
            continue
        x = tensors[i]
        table = op.BuiltinOptions()
        if table:
            opt = getattr(tflite, options[op.BuiltinOptionsType()])()
            opt.Init(table.Bytes, table.Pos)
        if kind in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            depth = kind == "DEPTHWISE_CONV_2D"
            w = (
                tensors[inputs[1]].transpose(3, 0, 1, 2)
                if depth
                else tensors[inputs[1]].transpose(0, 3, 1, 2)
            )
            k = w.shape[2]
            stride = opt.StrideH()
            pad = max(0, (shape(j)[1] - 1) * stride + k - shape(i)[1])
            relu = opt.FusedActivationFunction() == 3
            y = emit(
                "Conv",
                [x, const(w), const(tensors[inputs[2]])],
                out + "_conv" if relu else out,
                group=w.shape[0] if depth else 1,
                kernel_shape=[k, k],
                strides=[stride] * 2,
                pads=[pad // 2] * 2 + [(pad + 1) // 2] * 2,
            )
            if relu:
                emit("Clip", [y, const(np.float32(0)), const(np.float32(6))], out)
        elif kind == "PRELU":
            emit("PRelu", [x, const(tensors[inputs[1]].reshape(-1, 1, 1))], out)
        elif kind == "PAD":
            _, height, width, c = shape(i)
            emit(
                "Concat",
                [x, const(np.zeros((1, c, height, width), np.float32))],
                out,
                axis=1,
            )
        elif kind == "MAX_POOL_2D":
            emit("MaxPool", [x], out, kernel_shape=[2, 2], strides=[2, 2])
        elif kind == "ADD":
            emit("Add", [x, tensors[inputs[1]]], out)
        elif kind == "RESIZE_BILINEAR":
            emit(
                "Resize",
                [
                    x,
                    const(np.array([], np.float32)),
                    const(np.array([1, 1, 2, 2], np.float32)),
                ],
                out,
                mode="linear",
                coordinate_transformation_mode="half_pixel",
            )
        elif kind == "RESHAPE":
            y = emit("Transpose", [x], out + "_nhwc", perm=[0, 2, 3, 1])
            emit("Reshape", [y, const(np.array(shape(j), np.int64))], out)
        elif kind == "CONCATENATION":
            emit("Concat", [tensors[a] for a in inputs], out, axis=1)
        elif kind == "MEAN":
            emit("GlobalAveragePool", [x], out)
        elif kind == "FULLY_CONNECTED":
            if j == g.Outputs(3):
                continue  # World coordinates are outside this pixel-space API.
            w = tensors[inputs[1]][:, :, None, None]
            y = emit(
                "Conv",
                [x, const(w), const(tensors[inputs[2]])],
                out + "_conv",
                kernel_shape=[1, 1],
            )
            emit("Flatten", [y], out, axis=1)
        elif kind == "LOGISTIC":
            emit("Sigmoid", [x], out)
        else:
            raise ValueError(kind)
    size = shape(g.Inputs(0))[1]
    graph = h.make_graph(
        nodes,
        path.stem,
        [h.make_tensor_value_info("image", 1, [1, 3, size, size])],
        [h.make_tensor_value_info(name, 1, shape(i)) for i, name in outputs.items()],
        weights,
    )
    result = onnx.shape_inference.infer_shapes(
        h.make_model(graph, ir_version=7, opset_imports=[h.make_opsetid("", version)]),
        strict_mode=True,
    )
    if any(
        node.op_type in {"Pad", "Shape", "NonMaxSuppression"}
        for node in result.graph.node
    ):
        raise ValueError("Unexpected non-static or postprocessing operation")
    for info in [*result.graph.input, *result.graph.output, *result.graph.value_info]:
        if any(d.dim_value <= 0 for d in info.type.tensor_type.shape.dim):
            raise ValueError(f"Dynamic tensor {info.name}")
    onnx.checker.check_model(result)
    return result


def verify(path, onnx_path, names):
    """Require pointwise FP32 agreement for two seeded RGB fixtures."""
    ref = Interpreter(model_path=str(path), num_threads=1)
    ref.allocate_tensors()
    inp = ref.get_input_details()[0]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path), options, providers=["CPUExecutionProvider"]
    )
    errors = dict.fromkeys(names, 0.0)
    for seed in (42, 43):
        x = np.random.default_rng(seed).random(inp["shape"], dtype=np.float32)
        ref.set_tensor(inp["index"], x)
        ref.invoke()
        for name, desc, y in zip(
            names,
            ref.get_output_details(),
            session.run(names, {"image": x.transpose(0, 3, 1, 2)}),
        ):
            expected = ref.get_tensor(desc["index"])
            np.testing.assert_allclose(
                y, expected, atol=1e-3, rtol=1e-4, equal_nan=False, err_msg=name
            )
            errors[name] = max(errors[name], float(np.max(abs(y - expected))))
    return dict(
        inputs={v.name: v.shape for v in session.get_inputs()},
        outputs={v.name: v.shape for v in session.get_outputs()},
        max_abs=errors,
        atol=1e-3,
        rtol=1e-4,
        seeds=[42, 43],
        sha256=sha256_file(onnx_path),
    )


def export(root, x5_palm="original"):
    """Download the versioned archive if absent and publish a verified manifest."""
    root.mkdir(parents=True, exist_ok=True)
    task = root / "hand.task"
    if not task.exists():
        urllib.request.urlretrieve(URL, task)
    if sha256_file(task) != TASK_HASH:
        raise ValueError("Archive SHA-256 mismatch")
    report = dict(url=URL, sha256=TASK_HASH)
    with zipfile.ZipFile(task) as archive:
        for stage, (file, digest, names) in MODELS.items():
            path = Path(archive.extract(file, root))
            if sha256_file(path) != digest:
                raise ValueError(file)
            report[file] = digest
            versions = (11, 17) if x5_palm == "original" else (11,)
            for version in versions:
                dest = root / f"{stage}_{version}.onnx"
                model = lower(path, names, version)
                if stage == "palm" and x5_palm != "original":
                    from .x5_palm import optimize

                    model = optimize(model, dense=x5_palm == "split-dense")
                    report["x5_palm"] = x5_palm
                onnx.save(model, dest)
                report[dest.name] = dict(opset=version, **verify(path, dest, names))
    (root / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--x5-palm", choices=("original", "split", "split-dense"), default="original"
    )
    args = parser.parse_args()
    export(args.output_dir, args.x5_palm)
