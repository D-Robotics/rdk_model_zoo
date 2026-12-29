# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Public Kinetics-400 R3D-18 variant: source video pixels or prepared F32 clip."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from utils.py_utils.converted_featuremap import Runner, select

SAMPLE = Path(__file__).resolve().parents[2]
VARIANT = "tv-r3d18-k400-16x112-featuremap-int16-cpuptq-o1-20261105"
MEAN = [0.43216, 0.394666, 0.37645]
STD = [0.22803, 0.22145, 0.216989]


def preprocess(path):
    """Sample a middle 16-frame window at up to 15 fps, never repeat a still."""
    import torch
    from torchvision.models.video import R3D_18_Weights

    cap = cv2.VideoCapture(str(path))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) < 16 or not np.isfinite(fps) or fps <= 0:
        raise ValueError(
            "A genuine decoded video with at least 16 frames and known fps is required"
        )
    # Fit 15 intervals inside the decoded video and avoid duplicating frames at low fps.
    step = min(max(fps / 15.0, 1.0), (len(frames) - 1) / 15.0)
    start = max(0, (len(frames) - 1 - 15 * step) / 2)
    indices = np.rint(start + np.arange(16) * step).astype(int)
    if len(set(indices.tolist())) != 16:
        raise ValueError("Temporal input must contain 16 distinct video frames")
    # Torchvision expects a TCHW clip and produces CTHW after the spatial transform.
    clip = torch.from_numpy(np.stack([frames[i] for i in indices])).permute(0, 3, 1, 2)
    value = R3D_18_Weights.KINETICS400_V1.transforms()(clip).unsqueeze(0).numpy()
    return np.ascontiguousarray(value, dtype=np.float32), {
        "frame_indices": indices.tolist(),
        "decoded_frames": len(frames),
        "source_fps": fps,
        "effective_fps": fps / step,
        "spatial": "torchvision official bilinear resize128x171, center112",
        "frame_content_sha256": [hashlib.sha256(frames[i].tobytes()).hexdigest() for i in indices],
    }


def predictions(logits, labels, top_k=5):
    if (
        logits.shape != (1, 400)
        or logits.dtype != np.float32
        or not np.isfinite(logits).all()
        or len(labels) != 400
    ):
        raise ValueError("Expected all 400 finite F32 Kinetics logits and exact source labels")
    score = logits[0].astype(np.float64)
    # Subtract the largest logit to keep the softmax exponentials finite.
    score = np.exp(score - score.max())
    score /= score.sum()
    return [
        {"class_id": int(i), "label": labels[i], "score": float(score[i])}
        for i in np.argsort(-score)[:top_k]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["s100"], default="s100")
    parser.add_argument("--variant", default=VARIANT)
    parser.add_argument("--asset-id")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--backend", choices=["board", "source-onnx"], default="board")
    parser.add_argument("--source-onnx", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    selection = select(
        SAMPLE, args.target, args.variant, asset_id=args.asset_id, model_path=args.model_path
    )
    if args.dry_run:
        print(json.dumps({"asset_id": selection.asset.reference, "profile": selection.profile}))
        return 0
    if bool(args.video) == bool(args.clip):
        raise ValueError("Choose exactly one genuine video or prepared normalized F32 clip")
    value = preprocess(args.video)[0] if args.video else np.load(args.clip, allow_pickle=False)
    outputs = Runner(selection, backend=args.backend, source_onnx=args.source_onnx)(value)
    labels = json.loads((SAMPLE / "model/kinetics400_labels.json").read_text())
    print(
        json.dumps(
            {
                "backend": args.backend,
                "asset_id": selection.asset.reference,
                "predictions": predictions(outputs["logits"], labels),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
