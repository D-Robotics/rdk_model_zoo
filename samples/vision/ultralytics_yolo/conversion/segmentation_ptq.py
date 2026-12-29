# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Validate segmentation calibration and run the pinned mapper recipe."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from utils.py_utils.platforms import resolve_target
from .workflow import x5_toolchain, s_toolchain
from .mapper import S_MARCH


def digest(path):
    with path.open("rb") as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def validate_calibration(calibration, validation):
    """Validate all calibration images and reject overlap with COCO val2017."""
    import cv2

    def images(directory):
        return sorted(p for p in directory.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    paths = images(calibration)
    val = images(validation)
    if len(val) != 5000 or not paths:
        raise ValueError("Expected 5000 validation images and a nonempty calibration set")
    hashes = {digest(path) for path in val}
    names = {path.name for path in val}
    records = {}
    for path in paths:
        sha = digest(path)
        if sha in hashes or path.name in names:
            raise ValueError(f"Calibration overlaps validation: {path}")
        if cv2.imread(str(path)) is None:
            raise ValueError(f"Invalid calibration image: {path}")
        records[path.name] = sha
    return records


def toolchain(platform):
    target = resolve_target(platform)
    return s_toolchain(S_MARCH[target]) if target in S_MARCH else x5_toolchain()


def verify_onnx(path, expected, opset):
    """Check the opset and all public tensors before compilation."""
    import onnx
    import onnxruntime as ort

    graph = onnx.load(str(path), load_external_data=False)
    if [item.version for item in graph.opset_import if item.domain == ""] != [opset]:
        raise ValueError("ONNX opset does not match the selected platform")
    del graph
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), settings, providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if (len(inputs) != 1 or tuple(inputs[0].shape) != (1, 3, 640, 640)
            or inputs[0].type != "tensor(float)"
            or [out.name for out in outputs] != list(expected)
            or [tuple(out.shape) for out in outputs] != list(expected.values())
            or any(out.type != "tensor(float)" for out in outputs)):
        raise ValueError("Expected static float32 segmentation ONNX contract")


def compile_export(args, manifest, outputs, *, resize, pad, max_calibration=False):
    """Keep the generated YAML and calibration and artifact hashes for review."""
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    profile = toolchain(args.platform)
    if max_calibration and not profile.x5_protocol:
        raise ValueError("Max calibration requires the X5 toolchain")
    opset = 11 if profile.x5_protocol else 17
    if manifest.get("opset") != opset or manifest.get("onnx_sha256") != digest(args.onnx):
        raise ValueError(f"Expected a matching opset {opset} export manifest")
    verify_onnx(args.onnx, outputs, opset)
    records = validate_calibration(args.cal_images, args.val_images)
    args.output.mkdir(parents=True)
    (args.output / "calibration-sha256.json").write_text(json.dumps(records, indent=2))
    mapper = Path(__file__).with_name("mapper.py")
    command = [sys.executable, str(mapper), "--platform", args.platform,
               "--onnx", str(args.onnx.resolve()), "--cal-images", str(args.cal_images.resolve()),
               "--cal-sample", "false", "--calibration-resize", resize,
               "--calibration-pad", str(pad), "--calibration-interpolation", "linear",
               "--quantized", "int8", "--jobs", "2", "--output-dir", str(args.output.resolve()),
               "--ws", str((args.output / "work").resolve()), "--save-cache"]
    if max_calibration:
        command.append("--max-calibration")
    subprocess.run(command, check=True)
    extension = ".bin" if profile.x5_protocol else ".hbm"
    products = sorted(args.output.glob("*" + extension))
    if len(products) != 1:
        raise ValueError("Expected one standalone compiled artifact")
    reports = {str(path.relative_to(args.output)): digest(path)
               for path in sorted(args.output.rglob("*.html"))}
    receipt = {"calibration_type": "max" if max_calibration else "default",
               "opset": opset, "checkpoint_sha256": manifest["checkpoint_sha256"],
               "calibration_sha256": digest(args.output / "calibration-sha256.json"),
               "reports": reports, "platform": args.platform, "onnx_sha256": manifest["onnx_sha256"],
               "expected_output_dtype": "float32", "artifact": products[0].name,
               "artifact_sha256": digest(products[0])}
    (args.output / "conversion-manifest.json").write_text(json.dumps(receipt, indent=2))



def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("x5", "s100", "s100p", "s600"), required=True)
    for name in ("onnx", "manifest", "cal-images", "val-images", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    return parser
