# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Image-text retrieval over all 5,000 COCO validation images and 25,014 captions."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from samples.vision.clip.runtime.python.retrieval_images import PROFILES, image_tensor


ANNOTATIONS = "afe3b30e403dd7f228e2373023abbd60042a6e10ec6874d3652df034d289ebb9"


def digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def recalls(query, gallery, query_ids, gallery_ids):
    """Resolve equal similarities by original gallery order, with bounded RAM."""
    if len(query) != len(query_ids) or len(gallery) != len(gallery_ids) or not len(query):
        raise ValueError("Feature and owner counts must match")
    hits = np.zeros(3, dtype=np.int64)
    for start in range(0, len(query), 64):
        scores = query[start:start + 64] @ gallery.T
        order = np.argsort(-scores, axis=1, kind="stable")[:, :10]
        matches = gallery_ids[order] == query_ids[start:start + 64, None]
        hits += [matches[:, :k].any(1).sum() for k in (1, 5, 10)]
    return {f"recall_{k}": float(n / len(query)) for k, n in zip((1, 5, 10), hits)}


def features(predict, tensors, count, width=512):
    rows = np.empty((count, width), np.float32)
    seen = 0
    for index, tensor in enumerate(tensors):
        raw = np.asarray(predict(tensor))
        length = np.linalg.norm(raw)
        if raw.shape != (1, width) or not np.isfinite(length) or length < 1e-10:
            raise ValueError(f"Invalid embedding at index {index}")
        rows[index] = raw[0] / length
        seen += 1
        if seen % 250 == 0:
            print(f"{seen}/{count}", flush=True)
    if seen != count:
        raise ValueError("Feature list incomplete")
    return rows


def predictor(path, backend):
    if backend == "onnx":
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        entry, = session.get_inputs()
        return lambda tensor: session.run(None, {entry.name: tensor})[0]
    from utils.py_utils.platforms import require_execution_target
    require_execution_target(backend)
    from hbm_runtime import HB_HBMRuntime
    runtime = HB_HBMRuntime(str(path))
    name, = runtime.model_names

    def infer(tensor):
        raw = runtime.run({name: {"image": tensor}})
        value, = raw.get(name, raw).values()
        return value

    return infer


def image_inputs(records, root, checksum, profile="datacomp_b32"):
    # Text is encoded once for the entire gallery, separately from the image run.
    for record in records:
        path = root / record["file_name"]
        data = path.read_bytes()
        checksum.update(hashlib.sha256(data).digest())
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        yield image_tensor(frame, profile)


def evaluate(annotation, images, image_model, text_model, output, backend, cache, profile="datacomp_b32"):
    _, width = PROFILES[profile]
    if digest(annotation) != ANNOTATIONS:
        raise ValueError("Expected the official captions_val2017.json")
    dataset = json.loads(annotation.read_text())
    pictures = sorted(dataset["images"], key=lambda r: r["id"])
    captions = sorted(dataset["annotations"], key=lambda r: r["id"])
    image_ids = np.array([r["id"] for r in pictures])
    text_ids = np.array([r["image_id"] for r in captions])
    if len(pictures) != 5000 or len(captions) != 25014 or set(image_ids) != set(text_ids):
        raise ValueError("Incomplete caption retrieval split")
    output.mkdir(parents=True, exist_ok=False)
    text_hash = digest(text_model)
    if cache is None:
        from samples.vision.clip.runtime.python.simple_tokenizer import PromptTokenizer
        tokenizer = PromptTokenizer()
        inputs = (tokenizer([c["caption"]], truncate=True) for c in captions)
        texts = features(predictor(text_model, "onnx"), inputs, len(captions), width)
        np.save(output / "texts.npy", texts, allow_pickle=False)
        cache = output
        receipt = dict(annotations=ANNOTATIONS, text_sha256=text_hash, features=digest(cache / "texts.npy"))
        (cache / "texts.json").write_text(json.dumps(receipt, indent=2))
    else:
        receipt = json.loads((cache / "texts.json").read_text())
        if receipt != dict(annotations=ANNOTATIONS, text_sha256=text_hash, features=digest(cache / "texts.npy")):
            raise ValueError("Caption cache does not match the annotation and text model")
        texts = np.load(cache / "texts.npy", allow_pickle=False)
        if texts.shape != (25014, width) or not np.isfinite(texts).all():
            raise ValueError("Invalid caption embeddings")
    checksum = hashlib.sha256()
    visual = features(predictor(image_model, backend), image_inputs(pictures, images, checksum, profile),
                      len(pictures), width)
    np.save(output / "images.npy", visual, allow_pickle=False)
    result = dict(dataset="COCO captions val2017", images=len(pictures), captions=len(captions),
                  dataset_sha256=checksum.hexdigest(), annotation_sha256=ANNOTATIONS,
                  model_sha256=digest(image_model), text_sha256=text_hash, backend=backend,
                  text_features_sha256=receipt["features"], image_to_text=recalls(visual, texts, image_ids, text_ids),
                  text_to_image=recalls(texts, visual, text_ids, image_ids))
    if profile != "datacomp_b32":
        result.update(profile=profile, embedding_width=width)
    (output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("annotation", "images", "image-model", "text-model", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--backend", choices=("onnx", "x5", "s100", "s100p", "s600"), default="onnx")
    parser.add_argument("--profile", choices=tuple(PROFILES), default="datacomp_b32")
    parser.add_argument("--cache", type=Path, help="Reuse the verified CPU text gallery from an earlier run")
    evaluate(**vars(parser.parse_args()))
