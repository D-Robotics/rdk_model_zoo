# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Export a two-view YOLO26-S3D graph without scatter-based cost updates."""

import argparse
import shutil
import tempfile
from pathlib import Path
from types import MethodType

import onnx
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.nn.modules.block import StereoCostVolume


def cost_volume(module, pair):
    """Cache integer correlations and interpolate neighboring offsets out of place."""
    left, right = pair
    batch, channels, height, width = left.shape
    groups = module.groups

    def normalize(x):
        centered = x - x.mean(dim=(2, 3), keepdim=True)
        return F.normalize(centered.reshape(batch, groups, channels // groups, height, width), dim=2)

    left, right = normalize(left), normalize(right)
    cache = {}

    def shifted(offset):
        if offset not in cache:
            if offset >= width:
                value = left.new_zeros(batch, groups, height, width)
            elif offset == 0:
                value = (left * right).sum(2)
            else:
                overlap = (left[..., offset:] * right[..., :-offset]).sum(2)
                value = F.pad(overlap, (offset, 0))
            cache[offset] = value
        return cache[offset]

    levels = []
    for position in (module.d_norm.to(left.dtype) * width).tolist():
        lower = int(position)
        ratio = position - lower
        level = shifted(lower) * (1 - ratio)
        if ratio:
            level = level + shifted(lower + 1) * ratio
        levels.append(level)
    costs = module.aggregate(torch.cat(levels, dim=1))
    probabilities = torch.softmax(module.logit_scale * costs, dim=1)
    indices = torch.arange(module.num_levels, device=costs.device, dtype=costs.dtype)
    disparity = (probabilities * indices[None, :, None, None]).sum(dim=1, keepdim=True)
    disparity = disparity / max(module.num_levels - 1, 1)
    features = module.refine(costs)
    kernel = tuple(int(a) // int(b) for a, b in zip(disparity.shape[-2:], features.shape[-2:]))
    return torch.cat((F.avg_pool2d(disparity, kernel), features), dim=1)


AUX_FIELDS = ("lr_distance", "dimensions", "orientation", "depth_bins", "lr_logvar", "proj_offset")


def full_head(module, features):
    """Preserve the upstream 81 channels, then append uncertainty and projected center."""
    predictions = module.forward_head(features, **module.one2many)
    detection = module._inference(predictions)
    return torch.cat([detection, *(predictions[key] for key in AUX_FIELDS)], dim=1)


def export(source, output):
    """Keep the original ONNX export intact. Target the KITTI Chen geometry."""
    if output.resolve() == source.resolve():
        raise ValueError("Choose a distinct ONNX output")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        local = Path(tmp) / source.name
        shutil.copyfile(source, local)
        yolo = YOLO(str(local))
        volumes = [m for m in yolo.model.modules() if isinstance(m, StereoCostVolume)]
        if yolo.task != "s3d" or len(volumes) != 1:
            raise ValueError("Expected a YOLO26-S3D stereo checkpoint")
        volumes[0].forward = MethodType(cost_volume, volumes[0])
        head = yolo.model.model[-1]
        grid = head.depth_dfl.bin_values.detach().cpu().float().tolist()
        if len(grid) != 64 or not all(a < b for a, b in zip(grid, grid[1:])):
            raise ValueError("Expected 64 ordered log-depth bins")
        head.forward = MethodType(full_head, head)
        path = Path(yolo.export(format="onnx", opset=17, imgsz=[384, 1248], device="cpu", simplify=True))
        model = onnx.load(path)
        onnx.checker.check_model(model)
        inputs = [(v.name, [d.dim_value for d in v.type.tensor_type.shape.dim]) for v in model.graph.input]
        if inputs != [(name, [1, 3, 384, 1248]) for name in ("left_img", "right_img")]:
            raise ValueError(f"Unexpected stereo signature {inputs}")
        if any(node.op_type == "ScatterND" for node in model.graph.node):
            raise ValueError("Export retained scatter updates")
        if len(model.graph.output) != 1 or [
            d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim
        ] != [1, 84, 9828]:
            raise ValueError("Expected 84 channels including lr_logvar and proj_offset")
        model.metadata_props.add(key="s3d_log_depth_grid", value=str(grid))
        onnx.save(model, path)
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.weights, args.output)
