"""Export a normalized ONNX or Market checkpoint for X5 or S OE."""

import argparse
import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory


def _lower(model):
    """Rewrite audited static ONNX operators for the X5 compiler."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    (domain,) = model.opset_import
    if (
        domain.domain
        or domain.version not in (17, 20)
        or model.functions
        or model.training_info
    ):
        raise ValueError("Expected a static standard opset 17 or 20 inference graph")
    graph = model.graph
    shapes = onnx.shape_inference.infer_shapes(model).graph
    ranks = {
        v.name: len(v.type.tensor_type.shape.dim)
        for v in [*shapes.input, *shapes.value_info, *shapes.output]
    }
    tensors = {v.name: v for v in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant":
            attrs = {a.name: a for a in node.attribute}
            if (
                "value" not in attrs
                or not node.output
                or not attrs["value"].HasField("t")
            ):
                raise ValueError("Malformed Constant node")
            tensors[node.output[0]] = attrs["value"].t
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
        elif op in ("Split", "ReduceSum"):
            if len(node.input) != 2 or node.input[1] not in tensors:
                raise ValueError(f"Expected constant {op} parameters")
            values = numpy_helper.to_array(tensors[node.input[1]]).tolist()
            if not values:
                raise ValueError(f"Empty {op} parameters")
            del node.input[1]
            node.attribute.append(
                helper.make_attribute("split" if op == "Split" else "axes", values)
            )
        elif op == "Resize" and not node.input[1]:
            name = f"oe11_roi_{index}"
            graph.initializer.append(
                numpy_helper.from_array(np.empty(0, np.float32), name)
            )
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
                nodes.append(
                    helper.make_node("Transpose", [node.input[0]], [temp], perm=perm)
                )
                node.input[0] = temp
                final = node.output[0]
                node.output[0] = temp + "_out"
                nodes.append(node)
                nodes.append(
                    helper.make_node("Transpose", [node.output[0]], [final], perm=perm)
                )
                continue
        elif op not in {
            "Add",
            "AveragePool",
            "Clip",
            "Concat",
            "Constant",
            "Conv",
            "Div",
            "Expand",
            "Flatten",
            "Gather",
            "Gemm",
            "GlobalAveragePool",
            "GlobalMaxPool",
            "Identity",
            "MatMul",
            "MaxPool",
            "Mul",
            "Pad",
            "ReduceL2",
            "ReduceMean",
            "Shape",
            "Sigmoid",
            "Slice",
            "Sub",
            "Transpose",
        }:
            raise ValueError(f"Unaudited operator {op}")
        nodes.append(node)
    used = {x for node in nodes for x in node.input}
    del graph.node[:]
    graph.node.extend(
        n for n in nodes if n.op_type != "Constant" or n.output[0] in used
    )
    keep = [t for t in graph.initializer if t.name in used]
    del graph.initializer[:]
    graph.initializer.extend(keep)
    del graph.value_info[:]
    domain.version = 11
    model.ir_version = 7
    onnx.checker.check_model(model, full_check=True)
    return model


def _to_s(model):
    """Lower only the audited static float graph subset for S-series OE."""
    import onnx

    (domain,) = model.opset_import
    if domain.domain or model.functions or model.training_info:
        raise ValueError("Expected a standard inference graph")
    if domain.version == 17:
        return
    if domain.version != 20 or model.ir_version != 9:
        raise ValueError("Unsupported ReID ONNX version")
    for node in model.graph.node:
        if node.domain:
            raise ValueError("Custom operators are unsupported")
        if onnx.defs.get_schema(node.op_type, 20).since_version <= 17:
            continue
        # Split-13 supports explicit sizes but not Split-18's num_outputs.
        if (
            node.op_type == "Split"
            and len(node.input) == 2
            and node.input[1]
            and all(attr.name == "axis" for attr in node.attribute)
        ):
            continue
        # Reshape-19 extends element types; this graph only reshapes FP32 and integers.
        if node.op_type == "Reshape":
            continue
        raise ValueError(f"Unaudited opset transition for {node.op_type}")
    domain.version = 17
    model.ir_version = 8
    onnx.checker.check_model(model, full_check=True)


def _export(source, destination, opset):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import onnxslim

    if source.resolve() == destination.resolve():
        raise ValueError("Output must differ from source")
    model = onnx.load(source)
    (image,) = model.graph.input
    (embedding,) = model.graph.output
    dims = image.type.tensor_type.shape.dim
    if len(dims) != 4 or dims[1].dim_value != 3:
        raise ValueError("Expected NCHW RGB images")
    for dim, size in zip(dims, (1, 3, 448, 448)):
        if dim.dim_value not in (0, size):
            raise ValueError("Incompatible static input dimension")
        dim.dim_value = size
    producers = {name: node for node in model.graph.node for name in node.output}
    div = producers[embedding.name]
    if div.op_type != "Div" or producers[div.input[0]].op_type != "BatchNormalization":
        raise ValueError("Expected normalized batch-normalization embeddings")
    del model.graph.value_info[:]
    inferred = onnx.shape_inference.infer_shapes(model)
    cut = onnx.utils.Extractor(inferred).extract_model([image.name], [div.input[0]])
    cut = onnxslim.slim(cut)
    if opset == 11:
        _lower(cut)
    else:
        _to_s(cut)
    if cut.opset_import[0].version != opset:
        raise ValueError("Unexpected compiler input opset")
    onnx.checker.check_model(cut, full_check=True)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    sessions = [
        ort.InferenceSession(item, opts, providers=["CPUExecutionProvider"])
        for item in (str(source), cut.SerializeToString())
    ]
    for seed in range(3):
        crop = np.random.default_rng(seed).random((1, 3, 448, 448), dtype=np.float32)
        reference, raw = [
            session.run(None, {image.name: crop})[0] for session in sessions
        ]
        if (
            reference.shape != (1, 512)
            or raw.shape != (1, 512)
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Expected one finite 512-dimensional feature")
        norm = np.linalg.norm(raw.astype(np.float64))
        if not np.isfinite(norm) or not norm:
            raise ValueError("Invalid embedding norm")
        normalized = raw.astype(np.float64) / norm
        np.testing.assert_allclose(
            normalized, reference, atol=2e-4, rtol=1e-4, equal_nan=False
        )
        print(f"seed={seed} max_abs={np.abs(normalized - reference).max():.8g}")
    onnx.save(cut, destination)


def _market(weights, reference, output, opset):
    import numpy as np
    import onnxruntime as ort
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import ReidModel

    if len({p.resolve() for p in (weights, reference, output)}) != 3:
        raise ValueError("Use distinct checkpoint, float ONNX and BPU input paths")
    yolo = YOLO(str(weights))
    model = yolo.model.float().eval()
    if not isinstance(model, ReidModel) or model.model[-1].embed_dim != 512:
        raise ValueError("Expected a YOLO26-ReID model with 512 features")
    if (
        yolo.ckpt["train_args"]["imgsz"] != 448
        or "market-1501" not in str(yolo.ckpt["train_args"]["data"]).lower()
    ):
        raise ValueError("Expected a 448-pixel Market-1501 checkpoint")
    with TemporaryDirectory(dir=reference.parent) as tmp, torch.no_grad():
        path = Path(tmp) / "normalized.onnx"
        crops = torch.rand(3, 3, 448, 448, generator=torch.Generator().manual_seed(26))
        embeddings = [model(crop[None])[0].numpy() for crop in crops]
        model.model[-1].export = True
        # Reproduce the normalized upstream reference before compiler lowering.
        reference_opset = 17
        torch.onnx.export(
            model,
            crops[:1],
            str(path),
            opset_version=reference_opset,
            dynamo=False,
            input_names=["images"],
            output_names=["embeddings"],
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        for crop, expected in zip(crops, embeddings):
            (actual,) = session.run(None, {"images": crop[None].numpy()})
            np.testing.assert_allclose(
                actual, expected, atol=1e-5, rtol=1e-4, equal_nan=False
            )
            print(f"PyTorch vs ONNX max_abs={np.abs(actual - expected).max():.8g}")
        _export(path, output, opset)
        path.replace(reference)


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    """Validate the source before loading it and publish the manifest last."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights",
        type=Path,
        required=True,
        help="Normalized ONNX or trusted Market .pt",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="Compiler input ONNX"
    )
    parser.add_argument(
        "--opset", type=int, choices=(11, 17), required=True, help="11 for X5, 17 for S"
    )
    parser.add_argument("--sha256", required=True, help="Trusted input SHA-256")
    args = parser.parse_args(argv)
    src, out = args.weights, args.output
    if src.suffix not in (".pt", ".onnx") or out.suffix != ".onnx":
        parser.error("Expected .pt or .onnx input and .onnx output")
    if _sha(src) != args.sha256.lower():
        parser.error("Weight SHA-256 mismatch")
    out.parent.mkdir(parents=True, exist_ok=True)
    ref = out.with_suffix(".normalized.onnx")
    manifest = out.parent / "manifest.json"
    if out.exists() or (src.suffix == ".pt" and ref.exists()):
        raise FileExistsError("Refusing to replace an existing model")
    data = json.loads(manifest.read_text()) if manifest.exists() else {}
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object in manifest.json")
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / out.name
        if src.suffix == ".pt":
            # Keep the upstream reference graph at opset 17 before X5 lowering.
            _market(src, Path(tmp) / ref.name, stage, args.opset)
        else:
            _export(src, stage, args.opset)
        data[out.name] = dict(
            weights=src.name,
            input_sha256=args.sha256.lower(),
            opset=args.opset,
            sha256=_sha(stage),
        )
        record = Path(tmp) / "manifest.json"
        record.write_text(json.dumps(data, indent=2) + "\n")
        # Link without overwriting a concurrent export, then commit the manifest.
        with ExitStack() as rollback:
            for target in ([ref, out] if src.suffix == ".pt" else [out]):
                os.link(Path(tmp) / target.name, target)
                rollback.callback(target.unlink, missing_ok=True)
            record.replace(manifest)
            rollback.pop_all()


if __name__ == "__main__":
    main()
