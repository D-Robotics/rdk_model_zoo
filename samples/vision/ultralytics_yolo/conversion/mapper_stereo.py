# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compile paired YOLO26-S3D inputs from KITTI Chen training frames."""
import argparse
import hashlib
import json
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np
import yaml

from mapper import S_MARCH
from workflow import OnnxInput, make_conversion_plan, render_config, s_toolchain, x5_toolchain


def pair_list(root, count):
    train = root / "images/train"
    left, right = [
        {p.name for p in (train / side).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")}
        for side in ("left", "right")
    ]
    if left != right or not 0 < count <= len(left):
        raise ValueError("Expected matching KITTI training pairs and a valid sample count")
    return [(train / "left" / name, train / "right" / name)
            for name in sorted(random.Random(26).sample(sorted(left), count))]


def prepare_pair(left, right, normalized, *, siamese=False):
    if siamese:
        from stereo_image import stereo_canvas

        pair = stereo_canvas(left, right, siamese=True)
        tensors = [np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32)
                   for rgb in np.split(pair, 2, axis=2)]
        return [x / 255 for x in tensors] if normalized else tensors
    if left is None or right is None or left.shape != right.shape:
        raise ValueError("Unreadable or mismatched stereo images")
    height, width = left.shape[:2]
    scale = min(384 / height, 1248 / width, 1.0)
    h, w = round(height * scale), round(width * scale)
    y, x = (384 - h) // 2, (1248 - w) // 2
    tensors = []
    for image in (left, right):
        canvas = np.full((384, 1248, 3), 114, np.uint8)
        canvas[y:y+h, x:x+w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        if normalized:
            rgb /= 255
        tensors.append(rgb)
    return tensors


def paired_config(plan):
    config = yaml.safe_load(render_config(plan))
    inputs = config["input_parameters"]
    inputs["input_name"] = "left_img;right_img"
    for key in ("input_type_rt", "input_type_train", "input_layout_train", "norm_type", "scale_value"):
        inputs[key] = f"{inputs[key]};{inputs[key]}"
    cal = config["calibration_parameters"]
    if plan.toolchain.x5_protocol and plan.quantized == "int16":
        # The stereo matching branch is precision-sensitive. Do not force
        # its disparity softmax input and output back to eight bits.
        cal["optimization"] = "set_all_nodes_int16"
    cal["cal_data_dir"] = ";".join(str(plan.calibration_dir / side) for side in ("left", "right"))
    cal["cal_data_type"] = "float32;float32"
    return yaml.safe_dump(config, sort_keys=False)


def compile_stereo(args):
    import onnx

    model = onnx.load(args.onnx)
    graph = model.graph
    inputs = [(v.name, [d.dim_value for d in v.type.tensor_type.shape.dim], v.type.tensor_type.elem_type)
              for v in graph.input]
    if inputs != [(name, [1, 3, 384, 1248], onnx.TensorProto.FLOAT) for name in ("left_img", "right_img")]:
        raise ValueError("Expected left and right static KITTI inputs in order")
    channels = 14 if args.siamese else 84
    if len(graph.output) != 1 or [d.dim_value for d in graph.output[0].type.tensor_type.shape.dim] != [1, channels, 9828]:
        raise ValueError(f"Expected {channels}-channel stereo predictions")
    if args.siamese and (graph.output[0].name != "siamese_predictions" or
                          "siamese_checkpoint_sha256" not in {p.key for p in model.metadata_props}):
        raise ValueError("Expected an exported legacy stereo3ddet model")
    pairs = pair_list(args.root, args.count)
    profile = x5_toolchain() if args.platform == "x5" else s_toolchain(S_MARCH[args.platform])
    args.cal_images = args.root / "images/train"
    args.output_dir = args.ws
    plan = make_conversion_plan(args, profile, OnnxInput("left_img", "tensor(float)", 384, 1248))
    plan.workspace.mkdir(parents=True, exist_ok=False)
    plan.bpu_output_dir.mkdir()
    for side in ("left", "right"):
        (plan.calibration_dir / side).mkdir(parents=True)
    manifest = []
    for index, paths in enumerate(pairs):
        tensors = prepare_pair(*(cv2.imread(str(p)) for p in paths), plan.normalize_calibration,
                               siamese=args.siamese)
        for side, path, tensor in zip(("left", "right"), paths, tensors):
            dest = plan.calibration_dir / side / (f"{index:05d}" + plan.calibration_suffix)
            if plan.normalize_calibration:
                np.save(dest, tensor)
            else:
                tensor.tofile(dest)
            manifest.append(dict(side=side, frame=path.name, index=index,
                                 source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                 tensor_sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    (plan.workspace / "pairs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    plan.config_path.write_text(paired_config(plan))
    if not args.prepare_only:
        subprocess.run(plan.compiler_command, cwd=plan.workspace, check=True)
        artifact = plan.bpu_output_dir / (plan.model_prefix + profile.artifact_suffix)
        if not artifact.is_file() or not artifact.stat().st_size:
            raise RuntimeError("Compiler returned without a model")
        print(artifact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--siamese", action="store_true", help="Historical stereo3ddet graph")
    parser.add_argument("--platform", required=True, choices=("x5", *S_MARCH))
    parser.add_argument("--root", type=Path, required=True, help="KITTI Chen root containing images/train")
    parser.add_argument("--ws", type=Path, required=True, help="New output directory")
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--quantized", choices=("int8", "int16"), default="int8")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    compile_stereo(parser.parse_args())
