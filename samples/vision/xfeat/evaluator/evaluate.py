# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Capture board features and score against FP32 on the same HPatches pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
from utils.py_utils.assets import sha256_file
from utils.py_utils.image import read_bgr_image
from samples.vision.xfeat.runtime.python.cli import MARCH, check_path
from samples.vision.xfeat.runtime.python.matching import XFeat, NAMES, decode, match
from samples.vision.xfeat.runtime.python.preprocessing import encode, normalized


def sequences(root):
    """Enumerate complete reference-to-target sequences in stable order."""
    dirs = sorted(d for d in root.glob("[iv]_*") if d.is_dir())
    if not dirs:
        raise ValueError("Expected i_* or v_* sequences")
    for d in dirs:
        yield [d / f"{i}.ppm" for i in range(1, 7)], [
            d / f"H_1_{i}" for i in range(2, 7)
        ]


def provenance(a):
    check_path(a.model_path, a.target)
    files = {
        str(f.relative_to(a.dataset)): sha256_file(f)
        for images, labels in sequences(a.dataset)
        for f in images + labels
    }
    return dict(
        version=1,
        files=files,
        model=sha256_file(a.model_path),
        onnx=sha256_file(a.onnx),
        target=a.target,
        max_kpts=a.max_kpts,
        min_cossim=a.min_cossim,
        ransac_thresh=a.ransac_thresh,
    )


def capture(a):
    """Keep only sparse board results. No ONNX Runtime dependency on board."""
    meta = provenance(a)
    data = {"meta": json.dumps(meta, sort_keys=True)}
    model = XFeat(a.model_path, a.target, a.max_kpts)
    try:
        for i, (images, _) in enumerate(sequences(a.dataset)):
            for j, path in enumerate(images):
                result = model.predict(read_bgr_image(path))
                for k in ("keypoints", "descriptors"):
                    data[f"{i}_{j}_{k}"] = result[k]
    finally:
        model.close()
    with a.capture.open("xb") as f:
        np.savez_compressed(f, **data)
    return sha256_file(a.capture)


def project(points, H):
    p = np.column_stack([points, np.ones(len(points))]) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return p[:, :2] / p[:, 2:]


def visible(points, size):
    return np.all((points >= 0) & (points < size), axis=1)


def count_near(src, dst):
    if not len(dst):
        return 0
    count = 0
    for i in range(0, len(src), 128):
        delta = src[i : i + 128, None] - dst[None]
        count += int(((delta**2).sum(2) <= 9).any(1).sum())
    return count


def metrics(first, second, sizes, H, cosine, threshold):
    """Corner correctness, symmetric detection repeatability and match recall."""
    result = match(first, second, cosine, threshold)
    w, h = sizes[0]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    error = np.inf
    if result["homography"] is not None:
        diff = project(corners, H) - project(corners, result["homography"])
        error = np.linalg.norm(diff, axis=1).mean()
    p, q = first["keypoints"], second["keypoints"]
    u, v = project(p, H), project(q, np.linalg.inv(H))
    a, b = visible(u, sizes[1]), visible(v, sizes[0])
    repeat = (count_near(u[a], q[b]) + count_near(v[b], p[a])) / max(
        1, int(a.sum() + b.sum())
    )
    i, j = result["indices"].T
    good = a[i] & b[j] & (np.linalg.norm(u[i] - q[j], axis=1) <= 3)
    score = good.sum() / max(1, min(a.sum(), b.sum()))
    return [error <= t for t in (1, 3, 5)] + [repeat, score]


def score(a):
    """Require a trusted out-of-band hash before parsing the capture."""
    if sha256_file(a.capture) != a.sha256:
        raise ValueError("Capture SHA-256 mismatch")
    with np.load(a.capture, allow_pickle=False) as data:
        meta = json.loads(data["meta"].item())
        if meta != provenance(a):
            raise ValueError("Capture provenance mismatch")
        import onnxruntime as ort

        session = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])
        rows = {"fp32": [], "board": []}
        for i, (images, labels) in enumerate(sequences(a.dataset)):
            frames = {k: [] for k in rows}
            sizes = []
            for j, path in enumerate(images):
                image = read_bgr_image(path)
                sizes.append(image.shape[1::-1])
                raw = session.run(list(NAMES), {"image": normalized(encode(image))})
                frames["fp32"].append(decode(raw, sizes[-1], a.max_kpts))
                frames["board"].append(
                    {k: data[f"{i}_{j}_{k}"] for k in ("keypoints", "descriptors")}
                )
            for j, path in enumerate(labels, 1):
                H = np.loadtxt(path)
                if H.shape != (3, 3) or not np.isfinite(H).all():
                    raise ValueError(f"Invalid homography: {path}")
                for key, features in frames.items():
                    rows[key].append(
                        metrics(
                            features[0],
                            features[j],
                            (sizes[0], sizes[j]),
                            H,
                            a.min_cossim,
                            a.ransac_thresh,
                        )
                    )
    keys = ["MHA@1px", "MHA@3px", "MHA@5px", "Repeatability", "Matching Score"]
    return dict(
        pairs=len(rows["board"]),
        capture_sha256=a.sha256,
        model=meta["model"],
        onnx=meta["onnx"],
        target=a.target,
        **{k: dict(zip(keys, np.mean(v, axis=0).tolist())) for k, v in rows.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["capture", "score"])
    p.add_argument("--target", choices=MARCH, required=True)
    for name in ("dataset", "onnx", "model-path", "capture"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--sha256")
    p.add_argument("--max-kpts", type=int, default=1024)
    p.add_argument("--min-cossim", type=float, default=0.82)
    p.add_argument("--ransac-thresh", type=float, default=3.0)
    a = p.parse_args()
    if (
        not 1 <= a.max_kpts <= 307200
        or not -1 <= a.min_cossim <= 1
        or not 0 < a.ransac_thresh < np.inf
    ):
        p.error("Invalid matching options")
    print(
        capture(a)
        if a.mode == "capture"
        else json.dumps(score(a), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
