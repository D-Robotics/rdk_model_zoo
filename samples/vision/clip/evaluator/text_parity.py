# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compare the standalone MobileCLIP2-B text encoder on COCO captions."""
import argparse
import json
from pathlib import Path

import numpy as np

from samples.vision.clip.conversion.export_mobileclip import SOURCES
from samples.vision.clip.evaluator.retrieval import ANNOTATIONS, digest, predictor

SOURCE = SOURCES["mobileclip2_b.ts"]
COUNT = 25014


def validate(rows, count):
    if rows.shape != (count, 512) or rows.dtype != np.float32:
        raise ValueError("Expected one float32 vector of width 512 per caption")
    lengths = np.linalg.norm(rows, axis=1)
    if not np.isfinite(lengths).all() or np.any(np.abs(lengths - 1) > 1e-5):
        raise ValueError("Expected finite unit vectors")


def encode(predict, tokens):
    if tokens.dtype != np.int32 or tokens.shape != (COUNT, 77):
        raise ValueError("Invalid token array")
    if tokens.min() < 0 or tokens.max() >= 49408:
        raise ValueError("Token ID outside CLIP vocabulary")
    outputs = np.empty((COUNT, 512), dtype=np.float32)
    for i in range(COUNT):
        row = np.asarray(predict(tokens[i:i + 1]))
        validate(row, 1)
        outputs[i] = row[0]
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{COUNT}", flush=True)
    return outputs


def compare(expected, actual):
    validate(expected, COUNT)
    validate(actual, COUNT)
    error = np.abs(actual - expected)
    dots = np.einsum("ij,ij->i", expected, actual, dtype=np.float64)
    norms = [np.sqrt(np.einsum("ij,ij->i", x, x, dtype=np.float64)) for x in (expected, actual)]
    cosine = dots / (norms[0] * norms[1])
    failed = np.any(error > 1e-4 + 1e-4 * np.abs(expected), axis=1)
    return dict(captions=COUNT, max_abs=float(error.max()), mean_cosine=float(cosine.mean()),
                min_cosine=float(cosine.min()), mismatches=int(failed.sum()))


def reference(source, annotation, output):
    if digest(source) != SOURCE or digest(annotation) != ANNOTATIONS:
        raise ValueError("Expected pinned MobileCLIP2-B and COCO val2017 captions")
    import torch
    from samples.vision.clip.runtime.python.simple_tokenizer import PromptTokenizer

    captions = sorted(json.loads(annotation.read_text())["annotations"], key=lambda row: row["id"])
    tokens = PromptTokenizer()([c["caption"] for c in captions], truncate=True)
    model = torch.jit.load(str(source), map_location="cpu").float().eval()
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "tokens.npy", tokens, allow_pickle=False)
    with torch.inference_mode():
        rows = encode(lambda x: model(torch.from_numpy(x)).numpy(), tokens)
    np.save(output / "expected.npy", rows, allow_pickle=False)
    meta = dict(source=SOURCE, annotation=ANNOTATIONS, torch=str(torch.__version__),
                tokens=digest(output / "tokens.npy"), expected=digest(output / "expected.npy"))
    (output / "reference.json").write_text(json.dumps(meta, indent=2) + "\n")


def pack(model, output):
    """Move large constant tensors to external storage and prove byte-exact recovery."""
    import onnx

    output.mkdir(parents=True, exist_ok=False)
    graph = output / "external.onnx"
    proto = onnx.load(model, load_external_data=False)
    onnx.save_model(proto, graph, save_as_external_data=True, all_tensors_to_one_file=True,
                    location="weights.bin", size_threshold=4096, convert_attribute=True)
    del proto
    restored = onnx.load(graph)
    tensors = list(restored.graph.initializer)
    tensors.extend(attr.t for node in restored.graph.node for attr in node.attribute if attr.HasField("t"))
    for tensor in tensors:
        if tensor.HasField("data_location") and tensor.data_location == onnx.TensorProto.DEFAULT:
            tensor.ClearField("data_location")
    if restored.SerializeToString() != model.read_bytes() or not (output / "weights.bin").is_file():
        raise ValueError("Expected an inline text model with byte-exact recovery")
    hashes = {name: digest(output / name) for name in ("external.onnx", "weights.bin")}
    hashes["model"] = digest(model)
    (output / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")


def low_memory(model, directory):
    import onnxruntime as ort

    hashes = json.loads((directory / "hashes.json").read_text())
    expected = {name: digest(directory / name) for name in ("external.onnx", "weights.bin")}
    expected["model"] = digest(model)
    if expected != hashes:
        raise ValueError("External model digest mismatch")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    opts.add_session_config_entry("session.disable_prepacking", "1")
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(directory / "external.onnx"), opts, providers=["CPUExecutionProvider"])
    entry, = session.get_inputs()
    return (lambda tensor: session.run(None, {entry.name: tensor})[0]), hashes


def check(model, ref, output, external=None):
    import onnxruntime

    meta = json.loads((ref / "reference.json").read_text())
    if meta["source"] != SOURCE or meta["annotation"] != ANNOTATIONS:
        raise ValueError("Wrong reference model or dataset")
    for name in ("expected", "tokens"):
        if digest(ref / (name + ".npy")) != meta[name]:
            raise ValueError(f"Reference digest mismatch for {name}")
    tokens = np.load(ref / "tokens.npy", allow_pickle=False)
    expected = np.load(ref / "expected.npy", allow_pickle=False, mmap_mode="r")
    validate(expected, COUNT)
    output.mkdir(parents=True, exist_ok=False)
    if external is None:
        actual = encode(predictor(model, "onnx"), tokens)
    else:
        predict, hashes = low_memory(model, external)
        actual = encode(predict, tokens)
        del predict
    np.save(output / "actual.npy", actual, allow_pickle=False)
    metrics = compare(expected, actual)
    if external is not None:
        metrics["external"] = hashes
    metrics.update(reference=meta, backend="onnxruntime-cpu", runtime=onnxruntime.__version__,
                   model=digest(model), actual=digest(output / "actual.npy"))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if metrics["mismatches"]:
        raise ValueError("Text embeddings exceeded export tolerance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    create = commands.add_parser("reference")
    create.add_argument("--source", type=Path, required=True)
    create.add_argument("--annotation", type=Path, required=True)
    prepare = commands.add_parser("pack")
    prepare.add_argument("--model", type=Path, required=True)
    verify = commands.add_parser("check")
    verify.add_argument("--external", type=Path)
    verify.add_argument("--model", type=Path, required=True)
    verify.add_argument("--reference", type=Path, required=True)
    for command in (create, prepare, verify):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "reference":
        reference(args.source, args.annotation, args.output)
    elif args.action == "pack":
        pack(args.model, args.output)
    else:
        check(args.model, args.reference, args.output, args.external)
