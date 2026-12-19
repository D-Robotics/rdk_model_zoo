# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate original YOLO26-ReID ONNX embeddings on full Market-1501."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from samples.vision.osnet.evaluator.metrics import records, retrieval


def crop_tensor(image):
    """Resize RGB floats with half-pixel bilinear sampling."""
    rgb = image[:, :, ::-1].astype(np.float32) / 255
    resized = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(resized.transpose(2, 0, 1)[None])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--backend", choices=("onnx", "x5", "s100", "s100p", "s600"), default="onnx")
    parser.add_argument("--ort-threads", type=int, help="CPU ONNX Runtime intra-op threads (default 4)")
    args = parser.parse_args(argv)
    if args.ort_threads is not None and (args.backend != "onnx" or args.ort_threads < 1):
        parser.error("--ort-threads requires a positive integer and the onnx backend")
    return args


def main():
    args = parse_args()
    query = records(args.dataset / "query")
    gallery = records(args.dataset / "bounding_box_test")
    if (len(query), len(gallery)) != (3368, 15913):
        raise ValueError(
            f"Need 3368 query and 15913 valid gallery images, got {len(query)} and {len(gallery)}"
        )
    if args.backend == "onnx":
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = args.ort_threads or 4
        session = ort.InferenceSession(str(args.model), opts, providers=["CPUExecutionProvider"])
        image, = session.get_inputs()
        embedding, = session.get_outputs()
        if len(embedding.shape) != 2 or embedding.shape[1] != 512:
            raise ValueError("Expected a 512-dimensional embedding model")
        def predict(crop):
            return session.run(None, {image.name: crop_tensor(crop)})[0]

        backend = "onnxruntime-cpu"
        version = ort.__version__
    else:
        from samples.vision.ultralytics_yolo.runtime.python.dense_output import DenseOutput

        model = DenseOutput(args.model, args.backend)
        predict = model.predict
        backend = args.backend
        import hbm_runtime
        version = getattr(hbm_runtime, "__version__", None)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    features = np.empty((len(query) + len(gallery), 512), dtype=np.float32)
    digest = hashlib.sha256()
    for index, (path, _, _) in enumerate(query + gallery):
        data = path.read_bytes()
        digest.update(path.relative_to(args.dataset).as_posix().encode() + b"\0" + hashlib.sha256(data).digest())
        crop = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if crop is None:
            raise ValueError(f"Invalid crop {path}")
        vector = predict(crop)
        if vector.shape != (1, 512) or not np.isfinite(vector).all() or not np.linalg.norm(vector):
            raise ValueError(f"Invalid embedding for {path}")
        features[index] = vector[0]
        if (index + 1) % 500 == 0:
            print(f"Captured {index + 1}/{len(features)}", flush=True)
    np.save(args.output_dir / "features.npy", features)
    score = retrieval(query, gallery, features[:len(query)], features[len(query):])
    score.update(dataset="Market1501", dataset_sha256=digest.hexdigest(), backend=backend,
                 runtime_version=version, model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),
                 model=args.model.name, query=len(query), gallery=len(gallery), input_size=448)
    if args.backend == "onnx":
        score["ort_threads"] = opts.intra_op_num_threads
    (args.output_dir / "metrics.json").write_text(json.dumps(score, indent=2, allow_nan=False) + "\n")
    print(score)


if __name__ == "__main__":
    main()
