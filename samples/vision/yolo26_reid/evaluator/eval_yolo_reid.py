# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Evaluate original YOLO26-ReID ONNX embeddings on full Market-1501."""

import argparse
import hashlib
import json
import math
import shutil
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


def file_digest(path):
    """Hash a file in bounded chunks without loading weights into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            digest.update(chunk)
    return digest.digest()


def parse_args(argv=None):
    """Select full retrieval or paired first-100 query extraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("evaluate", "parity"):
        p = commands.add_parser(name)
        p.add_argument("--dataset", required=True, type=Path, help="Market-1501 root")
        p.add_argument(
            "--model", required=True, type=Path, help="ONNX or board artifact"
        )
        p.add_argument(
            "--output-dir", required=True, type=Path, help="New output directory"
        )
        boards = ("x5", "s100", "s100p", "s600")
        p.add_argument(
            "--backend",
            choices=boards if name == "parity" else ("onnx", *boards),
            required=name == "parity",
            default="onnx",
            help="Inference backend",
        )
        p.add_argument(
            "--batch-size",
            type=int,
            default=100,
            help="Flush interval for streamed features",
        )
        if name == "parity":
            p.add_argument(
                "--min-cosine",
                type=float,
                default=0.999999,
                help="Minimum accepted per-row cosine similarity",
            )
            p.add_argument(
                "--cpp", type=Path, required=True, help="Native ReID executable"
            )
        else:
            p.add_argument(
                "--ort-threads",
                type=int,
                default=None,
                help="CPU intra-op threads (default 4)",
            )
    a = parser.parse_args(argv)
    if a.batch_size <= 0:
        parser.error("Expected positive batch size")
    if getattr(a, "min_cosine", None) is not None and (
        not math.isfinite(a.min_cosine) or not -1 <= a.min_cosine <= 1
    ):
        parser.error("--min-cosine must be between -1 and 1")
    if getattr(a, "ort_threads", None) is not None and (
        a.backend != "onnx" or a.ort_threads < 1
    ):
        parser.error("--ort-threads requires ONNX and a positive value")
    return a


def _unit(value):
    vector = np.asarray(value, np.float64)
    if vector.shape != (1, 512):
        raise ValueError("Expected one 512-dimensional embedding")
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or not norm:
        raise ValueError("Invalid embedding norm")
    return vector[0] / norm


def _cosine(left, right):
    """Renormalize both stored rows in double precision before comparison."""
    a = _unit([left])
    b = _unit([right])
    if np.array_equal(a, b):
        return 1.0
    value = float(np.sum(a * b))
    if not -1.0 - 1e-12 <= value <= 1.0 + 1e-12:
        raise ValueError("Invalid cosine similarity")
    return max(-1.0, min(1.0, value))


def main(argv=None):
    """Stream descriptors into a memory-mapped file and score the ordered set."""
    import subprocess
    from contextlib import ExitStack

    a = parse_args(argv)
    query = records(a.dataset / "query")
    gallery = records(a.dataset / "bounding_box_test")
    paired = a.command == "parity"
    if paired:
        if len(query) < 100:
            raise ValueError("Expected at least 100 query crops")
        query, gallery = query[:100], []
    elif (len(query), len(gallery)) != (3368, 15913):
        raise ValueError("Expected 3368 queries and 15913 valid gallery images")
    if not a.model.is_file():
        raise FileNotFoundError(f"Missing model artifact: {a.model}")
    if paired and not a.cpp.is_file():
        raise FileNotFoundError(f"Missing native executable: {a.cpp}")
    rows = query + gallery
    with ExitStack() as stack:
        if a.backend == "onnx":
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = a.ort_threads or 4
            session = ort.InferenceSession(
                str(a.model), opts, providers=["CPUExecutionProvider"]
            )
            (image,) = session.get_inputs()
            (embedding,) = session.get_outputs()
            version = ort.__version__

            def predict(crop):
                return session.run([embedding.name], {image.name: crop_tensor(crop)})[0]
        else:
            from samples.vision.yolo26_reid.runtime.python.reid import Yolo26ReID

            model = Yolo26ReID(a.model, a.backend)
            stack.callback(model.close)
            predict = model.predict
            version = getattr(sys.modules.get("hbm_runtime"), "__version__", None)
        out = a.output_dir
        out.mkdir(parents=True, exist_ok=False)
        try:
            features = np.lib.format.open_memmap(
                out / "features.npy",
                "w+",
                np.float64 if paired else np.float32,
                (len(rows), 512),
            )
            model_sha = file_digest(a.model).hex()
            if paired:
                cpp = np.empty((100, 512), np.float64)
            digest = hashlib.sha256()
            for index, (path, _, _) in enumerate(rows):
                digest.update(
                    path.relative_to(a.dataset).as_posix().encode()
                    + b"\0"
                    + file_digest(path)
                )
                crop = cv2.imread(str(path))
                if crop is None:
                    raise ValueError(f"Invalid crop {path}")
                features[index] = _unit(predict(crop))
                if paired:
                    command = [
                        str(a.cpp.resolve()),
                        "--model-path",
                        str(a.model),
                        "--test-img",
                        str(path),
                        "--no-save",
                    ]
                    line = (
                        subprocess.check_output(command, text=True)
                        .strip()
                        .splitlines()[-1]
                    )
                    cpp[index] = _unit([json.loads(line)])
                if (index + 1) % a.batch_size == 0:
                    features.flush()
                    print(f"Captured {index + 1}/{len(rows)}", flush=True)
            features.flush()
            if paired:
                np.save(out / "cpp.npy", cpp)
                cosine = np.array(
                    [_cosine(left, right) for left, right in zip(features, cpp)]
                )
                score = dict(
                    min_cosine=float(cosine.min()),
                    mean_cosine=float(cosine.mean()),
                    cpp_sha256=file_digest(a.cpp).hex(),
                    paths=[p.name for p, _, _ in rows],
                )
            else:
                score = retrieval(
                    query, gallery, features[: len(query)], features[len(query) :]
                )
            score.update(
                dataset="Market1501",
                dataset_sha256=digest.hexdigest(),
                backend=a.backend,
                runtime_version=version,
                model_sha256=model_sha,
                model=a.model.name,
                query=len(query),
                gallery=len(gallery),
                input_size=448,
            )
            if a.backend == "onnx":
                score["ort_threads"] = opts.intra_op_num_threads
            if paired:
                passed = score["min_cosine"] >= a.min_cosine
                score["min_cosine_threshold"] = a.min_cosine
                score["status"] = "passed" if passed else "failed"
            (out / "metrics.json").write_text(
                json.dumps(score, indent=2, allow_nan=False) + "\n"
            )
            print(score)
        except BaseException:
            shutil.rmtree(out, ignore_errors=True)
            raise
    return 1 if paired and score["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
