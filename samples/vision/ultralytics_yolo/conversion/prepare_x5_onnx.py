# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Convert audited static inference graphs to X5 opset 11 and check every output."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


def lower(model):
    domain, = model.opset_import
    if domain.domain or domain.version not in (17, 20) or model.functions or model.training_info:
        raise ValueError("Expected a static standard opset 17 or 20 inference graph")
    graph = model.graph
    shapes = onnx.shape_inference.infer_shapes(model).graph
    ranks = {v.name: len(v.type.tensor_type.shape.dim)
             for v in [*shapes.input, *shapes.value_info, *shapes.output]}
    tensors = {v.name: v for v in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            tensors[node.output[0]] = node.attribute[0].t
    nodes = []
    for index, node in enumerate(graph.node):
        op = node.op_type
        if node.domain:
            raise ValueError(f"Custom operator {op}")
        attrs = {a.name: a for a in node.attribute}
        if op in ("Reshape", "BatchNormalization"):
            key = "allowzero" if op == "Reshape" else "training_mode"
            if key in attrs:
                if attrs[key].i:
                    raise ValueError(f"Unsupported {key}")
                node.attribute.remove(attrs[key])
        elif op == "LayerNormalization":
            if (len(node.input) != 3 or len(node.output) != 1 or not all(node.input)
                    or ("stash_type" in attrs and attrs["stash_type"].i != onnx.TensorProto.FLOAT)):
                raise ValueError("Expected single-output float LayerNormalization with bias")
            x, scale, bias = node.input
            rank = ranks[x]
            axis = attrs["axis"].i if "axis" in attrs else -1
            if not -rank <= axis < rank:
                raise ValueError("Invalid LayerNormalization axis")
            axes = list(range(axis % rank, rank))
            epsilon = attrs["epsilon"].f if "epsilon" in attrs else 1e-5
            prefix = f"oe11_ln_{index}_"
            graph.initializer.append(numpy_helper.from_array(np.array(epsilon, np.float32), prefix + "eps"))
            for operation, inputs, result in (
                ("ReduceMean", [x], "mean"),
                ("Sub", [x, prefix + "mean"], "center"),
                ("Mul", [prefix + "center"] * 2, "square"),
                ("ReduceMean", [prefix + "square"], "variance"),
                ("Add", [prefix + "variance", prefix + "eps"], "stabilized"),
                ("Sqrt", [prefix + "stabilized"], "std"),
                ("Div", [prefix + "center", prefix + "std"], "normalized"),
                ("Mul", [prefix + "normalized", scale], "scaled"),
                ("Add", [prefix + "scaled", bias], None),
            ):
                kwargs = dict(axes=axes, keepdims=1) if operation == "ReduceMean" else {}
                target = prefix + result if result else node.output[0]
                nodes.append(helper.make_node(operation, inputs, [target], **kwargs))
            continue
        elif op in ("Split", "ReduceSum", "Squeeze", "Unsqueeze"):
            if len(node.input) != 2 or node.input[1] not in tensors:
                raise ValueError(f"Expected constant {op} parameters")
            values = numpy_helper.to_array(tensors[node.input[1]]).tolist()
            if not values:
                raise ValueError(f"Empty {op} parameters")
            del node.input[1]
            node.attribute.append(helper.make_attribute("split" if op == "Split" else "axes", values))
        elif op == "Resize" and not node.input[1]:
            name = f"oe11_roi_{index}"
            graph.initializer.append(numpy_helper.from_array(np.empty(0, np.float32), name))
            node.input[1] = name
        elif op == "Softmax":
            rank = ranks[node.input[0]]
            axis = attrs["axis"].i if "axis" in attrs else -1
            if not -rank <= axis < rank:
                raise ValueError("Invalid Softmax axis")
            axis %= rank
            del node.attribute[:]
            node.attribute.append(helper.make_attribute("axis", rank - 1))
            if axis != rank - 1:
                # Opset 11 flattens all trailing axes. Move the normalized axis last.
                perm = list(range(rank))
                perm[axis], perm[-1] = perm[-1], perm[axis]
                temp = f"oe11_softmax_{index}"
                nodes.append(helper.make_node("Transpose", [node.input[0]], [temp], perm=perm))
                node.input[0] = temp
                final = node.output[0]
                node.output[0] = temp + "_out"
                nodes.append(node)
                nodes.append(helper.make_node("Transpose", [node.output[0]], [final], perm=perm))
                continue
        elif op not in {"Add", "AveragePool", "Clip", "Concat", "Constant", "Conv", "ConvTranspose", "Div", "Expand",
                        "Erf", "HardSigmoid", "Relu", "Flatten", "Gather", "Gemm", "GlobalAveragePool", "GlobalMaxPool", "Identity",
                        "MatMul", "MaxPool", "Mul", "Pad", "ReduceL2", "ReduceMean", "Shape", "Sigmoid",
                        "Slice", "Sub", "Transpose"}:
            raise ValueError(f"Unaudited operator {op}")
        nodes.append(node)
    used = {x for node in nodes for x in node.input}
    del graph.node[:]
    graph.node.extend(n for n in nodes if n.op_type != "Constant" or n.output[0] in used)
    keep = [t for t in graph.initializer if t.name in used]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    del graph.value_info[:]
    domain.version = 11
    model.ir_version = 7
    onnx.checker.check_model(model, full_check=True)
    return model


def convert(source, output):
    if source.resolve() == output.resolve() or output.exists():
        raise FileExistsError(output)
    model = lower(onnx.load(source))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sessions = [ort.InferenceSession(item, opts, providers=["CPUExecutionProvider"])
                for item in (str(source), model.SerializeToString())]
    for seed in range(3):
        rng = np.random.default_rng(seed)
        inputs = {item.name: rng.random(item.shape, dtype=np.float32) for item in sessions[0].get_inputs()}
        names = [item.name for item in sessions[0].get_outputs()]
        original, converted = [s.run(names, inputs) for s in sessions]
        for name, a, b in zip(names, original, converted):
            np.testing.assert_allclose(a, b, atol=2e-4, rtol=1e-4, equal_nan=False)
            print(f"{seed} {name} max_abs={np.abs(a-b).max():.8g}", flush=True)
    onnx.save(model, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    convert(args.source, args.output)
