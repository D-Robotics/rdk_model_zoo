# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""KITTI Chen stereo FP32 and board evaluation using the pinned upstream S3D validator."""
import argparse
import ast
import hashlib
import json
from bisect import bisect_right
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def unpack(raw, grid):
    import torch

    if raw.shape != (1, 84, 9828) or not np.isfinite(raw).all():
        raise ValueError("Expected finite full stereo predictions [1,84,9828]")
    if grid.shape != (64,) or not torch.isfinite(grid).all() or not torch.all(grid[1:] > grid[:-1]):
        raise ValueError("Invalid checkpoint depth grid")
    keys = ("det", "lr_distance", "dimensions", "orientation", "depth_bins", "lr_logvar", "proj_offset")
    pred = dict(zip(keys, torch.from_numpy(raw).split((7, 1, 3, 6, 64, 1, 2), dim=1)))
    pred["depth_bin_values"] = grid
    pred["depth"] = (pred["depth_bins"].softmax(1) * grid.view(1, 64, 1)).sum(1, keepdim=True)
    return pred


def unpack_siamese(raw):
    """Historical stereo3ddet exports have scalar depth and two orientation channels."""
    if raw.shape != (1, 14, 9828) or raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError("Expected finite FP32 stereo3ddet predictions [1,14,9828]")
    import torch

    keys = ("det", "lr_distance", "dimensions", "orientation", "depth")
    return dict(zip(keys, torch.from_numpy(raw).split((7, 1, 3, 2, 1), dim=1)))


def read_capture(path, hashes, previous, channels=84):
    with np.load(path, allow_pickle=False) as record:
        identity = (str(record["backend"]), str(record["model_sha256"]))
        if identity[0] not in ("x5", "s100", "s100p", "s600") or len(identity[1]) != 64:
            raise ValueError("Invalid capture identity")
        if previous is not None and previous != identity:
            raise ValueError("Mixed board or model in capture")
        if record["inputs"].tolist() != hashes:
            raise ValueError(f"Stereo input mismatch for {path}")
        raw = record["raw"]
        if raw.dtype != np.float32 or raw.shape != (1, channels, 9828):
            raise ValueError("Expected full FP32 predictions")
        return raw, identity


def write_camera(directory, stem, calib, grid, *, siamese=False):
    """Export one loader-adjusted camera and the exact log-depth grid for C++."""
    values = np.asarray([calib[k] for k in ("fx", "fy", "cx", "cy", "baseline")], dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64 if siamese else np.float32)
    if siamese:
        valid = grid.shape == (3,) and grid[0] > 0 and np.all(grid[1:] >= 0)
    else:
        valid = grid.shape == (64,) and np.all(np.diff(grid) > 0)
    if (not valid or not np.isfinite(grid).all()
            or not np.isfinite(values).all() or np.any(values[[0, 1, 4]] <= 0)):
        raise ValueError("Invalid S3D calibration or depth grid")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / (stem + ".camera")).open("x") as stream:
        np.savetxt(stream, np.concatenate([values, grid]))


class DepthErrors:
    """Depth errors on same-class matches in the left image, before any difficulty filter."""

    def __init__(self, names):
        self.names = dict(names)
        self.counts = {k: 0 for k in names}
        self.errors = {k: [] for k in names}
        self.boundaries = (20, 40, 60)
        self.range_counts = [0] * (len(self.boundaries) + 1)
        self.range_errors = [[] for _ in self.range_counts]

    @staticmethod
    def _iou(a, b):
        def area(box):
            return (box[2] - box[0]) * (box[3] - box[1])

        w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return w * h / (area(a) + area(b) - w * h)

    def add(self, targets, predictions):
        remaining = {}
        for i, (label, z, box) in enumerate(targets):
            if not np.isfinite([z, *box]).all() or z <= 0 or box[2] <= box[0] or box[3] <= box[1]:
                raise ValueError("Invalid KITTI depth target")
            self.counts[label] += 1
            self.range_counts[bisect_right(self.boundaries, z)] += 1
            remaining[i] = (label, z, box)
        for label, score, z, box in sorted(predictions, key=lambda row: -row[1]):
            if not np.isfinite([score, z, *box]).all():
                raise ValueError("Invalid depth prediction")
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            candidates = ((self._iou(box, gt), i) for i, (cls, _, gt) in remaining.items() if cls == label)
            overlap, index = max(candidates, default=(0, -1))
            if overlap >= .5:
                _, actual, _ = remaining.pop(index)
                error = float(z) - float(actual)
                item = (error, abs(error) / actual)
                self.errors[label].append(item)
                self.range_errors[bisect_right(self.boundaries, actual)].append(item)

    def report(self):
        def describe(count, values):
            return dict(targets=count, matched=len(values),
                        mae_m=float(np.mean([abs(v[0]) for v in values])) if values else None,
                        abs_rel=float(np.mean([v[1] for v in values])) if values else None)

        ranges = []
        edges = (0, *self.boundaries, None)
        for i, values in enumerate(self.range_errors):
            bias = float(np.mean([v[0] for v in values])) if values else None
            ranges.append(dict(min_m=edges[i], max_m=edges[i + 1], bias_m=bias,
                               **describe(self.range_counts[i], values)))
        all_errors = [v for k in self.names for v in self.errors[k]]
        return dict(left_iou=0.5, overall=describe(sum(self.counts.values()), all_errors),
                    classes={name: describe(self.counts[k], self.errors[k]) for k, name in self.names.items()},
                    by_depth=ranges)

    def update(self, batch, boxes):
        from ultralytics.models.yolo.s3d.val import Box3D, _reverse_letterbox_calib, compute_letterbox_params

        height, width = map(int, batch["ori_shape"][0])
        scale, px, py = compute_letterbox_params(height, width, [384, 1248])
        calib = _reverse_letterbox_calib(batch["calib"][0], scale, px, py, width, height)
        targets = []
        for lab in batch["labels"][0]:
            obj = Box3D.from_label(lab, calib, class_names=self.names, image_hw=(height, width))
            if obj is None:
                raise ValueError("Cannot decode KITTI depth target")
            left = lab["left_box"]
            x = (left["center_x"] * 1248 - px) / scale
            y = (left["center_y"] * 384 - py) / scale
            dx, dy = left["width"] * 624 / scale, left["height"] * 192 / scale
            targets.append((obj.class_id, float(obj.center_3d[2]), (x - dx, y - dy, x + dx, y + dy)))
        predictions = []
        for obj in boxes:
            box = obj.project_to_2d(calib)
            if box is not None:
                predictions.append((obj.class_id, float(obj.confidence), float(obj.center_3d[2]), tuple(map(float, box))))
        self.add(targets, predictions)


def evaluate(model, root, output, split, capture=None, camera_dir=None, siamese=False, depth_errors=False):
    if siamese and depth_errors:
        raise ValueError("Depth diagnostics require the 84-channel S3D validator")
    import onnxruntime as ort
    import torch
    import yaml
    if siamese:
        from ultralytics.models.yolo.stereo3ddet.preprocess import compute_letterbox_params
        from ultralytics.models.yolo.stereo3ddet.val import Stereo3DDetValidator
    else:
        from ultralytics.models.yolo.s3d.val import Stereo3DDetValidator
    from ultralytics.utils import ROOT

    config = ROOT / "cfg/datasets" / ("kitti-stereo.yaml" if siamese else "kitti-stereo-chen.yaml")
    data = yaml.safe_load(config.read_text())
    data["val"] = dict(type="kitti_stereo", split=split, root=str(root.resolve()))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1 if siamese else 3
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    if siamese:
        out, = session.get_outputs()
        if out.name != "siamese_predictions" or out.shape != [1, 14, 9828] or "siamese_checkpoint_sha256" not in meta:
            raise ValueError("Expected an exported legacy stereo3ddet model")
        names = data["names"] = {0: "Car", 1: "Pedestrian", 2: "Cyclist"}
    else:
        grid = torch.tensor(json.loads(meta["s3d_log_depth_grid"]), dtype=torch.float32)
        names = ast.literal_eval(meta["names"])
    if names != data["names"]:
        raise ValueError("Inconsistent KITTI class order")
    args = dict(task="stereo3ddet" if siamese else "s3d", imgsz=[384, 1248], split=split, plots=False, workers=0,
                conf=0.001, iou=0.7, batch=1, device="cpu")
    val = Stereo3DDetValidator(args=args.copy(), save_dir=output.parent)
    if siamese:
        val.args.use_dense_alignment = False
        args["use_dense_alignment"] = False
    val.data = data
    val.device = torch.device("cpu")
    val.init_metrics(SimpleNamespace(names=names))
    depth = DepthErrors(names) if depth_errors else None
    loader = val.get_dataloader(data["val"], 1)
    expected = {"test": 3769, "dev": 540}[split]
    if len(loader.dataset) != expected:
        raise ValueError(f"Unexpected {split} size {len(loader.dataset)}")
    digest = hashlib.sha256()
    seen = set()
    identity = None
    if capture is not None and len(list(capture.glob("*.npz"))) != expected:
        raise ValueError("Incomplete stereo capture")
    for i, batch in enumerate(loader):
        left = Path(batch["im_file"][0])
        if left.stem in seen:
            raise ValueError(f"Repeated frame {left}")
        seen.add(left.stem)
        hashes = []
        for path in (left, root / "images" / split / "right" / left.name,
                     root / "calib" / split / (left.stem + ".txt"),
                     root / "labels" / split / (left.stem + ".txt")):
            file_hash = hashlib.sha256(path.read_bytes())
            hashes.append(file_hash.hexdigest())
            digest.update(path.name.encode() + file_hash.digest())
        batch = val.preprocess(batch)
        if camera_dir is not None and i == 0:
            if siamese:
                transform = compute_letterbox_params(*batch["ori_shape"][0], [384, 1248])
                write_camera(camera_dir, left.stem, batch["calib"][0], transform, siamese=True)
            else:
                write_camera(camera_dir, left.stem, batch["calib"][0], grid)
        image = batch["img"].numpy()
        if image.shape != (1, 6, 384, 1248):
            raise ValueError(image.shape)
        if capture is None:
            raw, = session.run(None, {"left_img": image[:, :3], "right_img": image[:, 3:]})
        else:
            raw, identity = read_capture(capture / (left.stem + ".npz"), hashes[:2], identity, 14 if siamese else 84)
        predictions = val.postprocess(unpack_siamese(raw) if siamese else unpack(raw, grid))
        if depth is not None:
            depth.update(batch, predictions[0])
        val.update_metrics(predictions, batch)
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{expected} pairs", flush=True)
    if val.seen != expected or len(seen) != expected:
        raise ValueError("Incomplete KITTI evaluation")
    result = dict(dataset="kitti-stereo-chen", split=split, pairs=expected, sha256=digest.hexdigest(),
                  model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(), backend="onnxruntime-cpu",
                  config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(), settings=args,
                  metrics={k: float(v) for k, v in val.get_stats().items()})
    if depth is not None:
        result["depth_errors"] = depth.report()
    if identity is not None:
        result["reference_onnx_sha256"] = result["model_sha256"]
        result["backend"], result["model_sha256"] = identity
    payload = json.dumps(result, allow_nan=False, indent=2)
    with output.open("x") as stream:
        stream.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--capture", type=Path, help="Board NPZ directory. Use the matching FP32 ONNX for metadata.")
    parser.add_argument("--camera-dir", type=Path, help="Export first pair calibration for the C++ benchmark")
    parser.add_argument("--siamese", action="store_true", help="Use the historical stereo3ddet validator")
    parser.add_argument("--depth-errors", action="store_true", help="Report matched object depth MAE and AbsRel")
    args = parser.parse_args()
    evaluate(args.model, args.root, args.output, args.split, args.capture, args.camera_dir, args.siamese, args.depth_errors)
