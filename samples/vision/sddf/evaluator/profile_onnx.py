"""Profile the exported single-image float graph with ONNX shape inference."""
import argparse
from collections import Counter
import json
import math

import onnx


def profile(path):
    """Count stored scalars and dense Conv multiply-adds for fixed 640x640 input."""
    model = onnx.shape_inference.infer_shapes(onnx.load(str(path)))
    graph = model.graph
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in [*graph.input, *graph.output, *graph.value_info]}
    weights = {i.name: list(i.dims) for i in graph.initializer}
    shapes.update(weights)
    ops = Counter(n.op_type for n in graph.node)
    if any(op in ops for op in ["MatMul", "Gemm", "ConvTranspose"]):
        raise ValueError("This profile supports convolutional SDDF graphs only")
    flops = 0
    for node in graph.node:
        if node.op_type == "Conv":
            out = shapes[node.output[0]]
            kernel = shapes[node.input[1]]
            if len(out) != 4 or len(kernel) != 4 or min(out + kernel) <= 0:
                raise ValueError(f"Missing static dimensions at {node.name}")
            flops += 2 * math.prod(out) * math.prod(kernel[1:])
    if not flops:
        raise ValueError("No convolutional work found")
    return dict(parameter_count=sum(math.prod(dims) for dims in weights.values()),
                gflops=flops / 1e9, convolutions=ops["Conv"],
                method="ONNX initializer elements, Conv MAC x 2, batch 1, 640x640")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx")
    print(json.dumps(profile(parser.parse_args().onnx), indent=2))
