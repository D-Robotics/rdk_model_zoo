"""X5-specific lowering and post-Mapper validation for the pinned palm graph."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def split_slopes(alpha):
    """Factor large negative slopes into two sign-safe PReLUs for Mapper 1.24."""
    # A positive first slope preserves the sign. Powers of two make the
    # rescaling exact for the pinned float16 weights promoted to float32.
    peak = alpha.max()
    factor = np.where(alpha < -peak, 4, 1).astype(alpha.dtype)
    reduced = alpha / factor
    if peak <= 0 or -reduced.min() > peak:
        raise ValueError("Unsupported PReLU slope range")
    return factor, reduced


def expand_downsample(node, weight):
    """Represent stride-2 depthwise Conv as a diagonal dense Conv on X5."""
    kernel = numpy_helper.to_array(weight)
    channels = len(kernel)
    group = next(a for a in node.attribute if a.name == "group")
    if kernel.shape != (channels, 1, 5, 5) or group.i != channels:
        raise ValueError(f"Unexpected depthwise kernel at {node.name}")
    dense = np.zeros((channels, channels, 5, 5), kernel.dtype)
    idx = np.arange(channels)
    dense[idx, idx] = kernel[:, 0]
    weight.CopyFrom(numpy_helper.from_array(dense, weight.name))
    group.i = 1


def optimize(model, dense=False):
    """Apply only to the pinned X5 detector before numeric verification."""
    weights = {p.name: p for p in model.graph.initializer}
    nodes = []
    for node in model.graph.node:
        if dense and node.name in {
            "tensor_159",
            "tensor_181",
            "tensor_203",
            "tensor_225",
        }:
            expand_downsample(node, weights[node.input[1]])
        if node.op_type == "PRelu":
            weight = weights[node.input[1]]
            alpha = numpy_helper.to_array(weight)
            if -alpha.min() > alpha.max():
                factor, reduced = split_slopes(alpha)
                name = node.name + "_scale"
                output = node.name + "_scaled"
                model.graph.initializer.append(numpy_helper.from_array(factor, name))
                nodes.append(
                    helper.make_node(
                        "PRelu", [node.input[0], name], [output], name=output
                    )
                )
                node.input[0] = output
                weight.CopyFrom(numpy_helper.from_array(reduced, weight.name))
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return model


def slopes(model, op):
    weights = {p.name: p for p in model.graph.initializer}
    return {
        node.name: numpy_helper.to_array(weights[node.input[1]]).flatten()
        for node in model.graph.node
        if node.op_type == op
    }


def check_signs(reference, quantized):
    """Fail if a nonzero per-channel slope reverses sign in the quantized graph."""
    source = slopes(reference, "PRelu")
    actual = slopes(quantized, "HzSPRelu")
    if not source or source.keys() != actual.keys():
        raise ValueError("Missing or renamed X5 PReLU nodes")
    errors = {}
    for name, alpha in source.items():
        q = actual[name]
        if q.shape != alpha.shape:
            raise ValueError(f"Channel count changed at {name}")
        wrong = int(np.count_nonzero(np.sign(alpha) * np.sign(q) < 0))
        if wrong:
            errors[name] = wrong
    if errors:
        raise ValueError(f"Reversed PReLU slopes by node: {errors}")
    return len(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--quantized", required=True, type=Path)
    args = parser.parse_args()
    count = check_signs(onnx.load(args.reference), onnx.load(args.quantized))
    print(f"Checked {count} PReLU nodes with no reversed slopes")
