"""Verify batched predictions and compare two models on the frozen XY protocol."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from utils.py_utils.assets import sha256_file
from .full import COUNT

MODES = ("pipeline", "oracle_roi")
LIMITS = {"PCK@0.2": 0.02, "PCK@0.1": 0.03, "AUC": 0.02, "detection_rate": 0.02}
EPE_LIMIT = 0.15


def read_run(folder, checksums, identity, records):
    """The caller supplies an independently captured checksum list and model pins."""
    lines = checksums.read_text().splitlines()
    names = [f"{i:05d}.json.gz" for i in range(0, len(records), 100)]
    if (
        len(lines) != len(names)
        or sorted(p.name for p in folder.glob("*.json.gz")) != names
    ):
        raise ValueError("Incomplete batch set")
    rows = []
    for name, line in zip(names, lines):
        expected, filename = line.split(maxsplit=1)
        path = folder / name
        if Path(filename).name != name or sha256_file(path) != expected:
            raise ValueError("Prediction hash mismatch")
        chunk = json.loads(gzip.decompress(path.read_bytes()))
        if chunk["identity"] != identity or len(chunk["rows"]) != min(
            100, len(records) - len(rows)
        ):
            raise ValueError("Wrong run identity or length")
        rows.extend(chunk["rows"])
    if [r["image"] for r in rows] != [r["image"] for r in records]:
        raise ValueError("Wrong prediction order")
    return rows


def relative_z(points):
    """Scale-free diagnostic, not metric 3D reconstruction."""
    parents = [0 if i % 4 == 1 else i - 1 for i in range(1, 21)]
    bones = points[:, 1:] - points[:, parents]
    scale = np.sqrt(np.mean(np.sum(bones * bones, axis=2), axis=1))
    if np.any(scale <= 0):
        raise ValueError("Degenerate skeleton")
    return (points[:, :, 2] - points[:, 0:1, 2]) / scale[:, None]


def measure(records, rows, mode):
    if len(rows) != len(records) or not records:
        raise ValueError("Incomplete predictions")
    pred = np.zeros((len(rows), 21, 3))
    found = np.zeros(len(rows), bool)
    absent = 0
    for i, row in enumerate(rows):
        hand = row[mode]
        if hand is None:
            if mode == "oracle_roi":
                raise ValueError("No oracle output")
            absent += 1
            continue
        xyz = np.asarray(hand["landmarks"], float)
        if (
            xyz.shape != (21, 3)
            or not np.isfinite(xyz).all()
            or not 0 <= hand["hand_flag"] <= 1
            or not 0 <= hand["handedness"] <= 1
            or hand["label"] != ("Right" if hand["handedness"] >= 0.5 else "Left")
        ):
            raise ValueError("Invalid prediction")
        pred[i] = xyz
        found[i] = hand["hand_flag"] >= 0.5
    xy = np.array([r["xy"] for r in records])
    scale = np.ptp(xy, axis=1).max(axis=1)
    if not np.all(scale > 0) or not np.isfinite(xy).all():
        raise ValueError("Invalid GT bounds")
    error = np.linalg.norm(pred[:, :, :2] - xy, axis=2)
    error[~found] = np.inf
    d = error / scale[:, None]
    pck = {f"PCK@{t}": float((d <= t).mean()) for t in (0.05, 0.1, 0.2)}
    z = None
    if found.any():
        gt = np.array([r["xyz"] for r in records])
        z = float(np.abs(relative_z(gt[found]) - relative_z(pred[found]))[:, 1:].mean())
    metrics = dict(
        total=len(rows),
        detected=int(found.sum()),
        detection_rate=float(found.mean()),
        palm_miss=absent,
        presence_miss=int((~found).sum()) - absent,
        AUC=float(np.maximum(0, 1 - d / 0.2).mean()),
        EPE_px=float(error[found].mean()) if found.any() else None,
        relative_z_mae=z,
        **pck,
    )
    return metrics, error.mean(axis=1)


def compare(a, b):
    ref, x = a
    board, y = b
    both = np.isfinite(x) & np.isfinite(y)
    shared = dict(
        count=int(both.sum()),
        lost=int((np.isfinite(x) & ~both).sum()),
        gained=int((np.isfinite(y) & ~both).sum()),
        fp32_epe=float(x[both].mean()) if both.any() else None,
        board_epe=float(y[both].mean()) if both.any() else None,
    )
    delta = {k: board[k] - ref[k] for k in LIMITS}
    passed = {k: board[k] >= ref[k] - limit for k, limit in LIMITS.items()}
    passed["EPE_px"] = (
        ref["EPE_px"] is not None
        and board["EPE_px"] is not None
        and board["EPE_px"] <= ref["EPE_px"] * (1 + EPE_LIMIT)
    )
    cases = np.flatnonzero(both)
    worst = cases[np.argsort((y[both] - x[both]))[::-1][:20]]
    return dict(
        fp32=ref,
        board=board,
        shared=shared,
        delta=delta,
        checks=passed,
        relative_pass=all(passed.values()),
        largest_epe_increases=worst.tolist(),
        lost_ids=np.flatnonzero(np.isfinite(x) & ~both).tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "pins", "fp32", "board", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--target", required=True, choices=["x5", "s100", "s100p", "s600"])
    args = p.parse_args()
    pins = json.loads(args.pins.read_text())
    rows = json.loads(args.dataset.read_bytes())
    if (
        len(rows) != COUNT
        or sha256_file(args.dataset) != pins["dataset"]
        or any(r["image"] != f"evaluation/rgb/{i:08d}.jpg" for i, r in enumerate(rows))
    ):
        raise ValueError("Expected the complete pinned split")
    result = dict(
        protocol="fh-v1",
        dataset=pins["dataset"],
        target=args.target,
        limits=LIMITS,
        epe_limit=EPE_LIMIT,
    )
    runs = []
    for target, folder in (("onnx", args.fp32), (args.target, args.board)):
        models = pins[target]
        if len(models) != 2 or any(len(h) != 64 for h in models):
            raise ValueError("Expected paired model hashes")
        identity = dict(
            target=target, models=models, dataset=pins["dataset"], protocol="fh-v1"
        )
        checks = folder.with_suffix(".sha256")
        predictions = read_run(folder, checks, identity, rows)
        result[target] = dict(models=models, checksums_sha256=sha256_file(checks))
        runs.append({m: measure(rows, predictions, m) for m in MODES})
    for mode in MODES:
        result[mode] = compare(runs[0][mode], runs[1][mode])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(sha256_file(args.output))


if __name__ == "__main__":
    main()
