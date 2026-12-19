# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0
"""Compare byte-exact C++ and Python stereo heads without retaining native output files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from samples.vision.ultralytics_yolo.evaluator.eval_yolo_s3d import read_capture


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample(root):
    directory = root / "images" / "test"
    left = sorted((directory / "left").glob("*.jpg"))
    right = sorted((directory / "right").glob("*.jpg"))
    if len(left) != 3769 or [p.name for p in left] != [p.name for p in right]:
        raise ValueError("Expected 3769 matched test pairs")
    for i in range(100):
        index = i * (len(left) - 1) // 99
        yield index, left[index], right[index]


def digest(raw, channels):
    if raw.dtype != np.float32 or raw.size != channels * 9828 or not np.isfinite(raw).all():
        raise ValueError("Invalid floating-point stereo output")
    return hashlib.sha256(raw.tobytes()).hexdigest()


def collect(root, model, executable, backend, siamese=False):
    channels = 14 if siamese else 84
    report = dict(model_sha256=sha(model), exe_sha256=sha(executable),
                  backend=backend, channels=channels, images=[])
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "result.f32"
        for index, left, right in sample(root):
            command = [executable.resolve(), model, left, right, out]
            subprocess.run(command + (["--siamese"] if siamese else []), check=True)
            if out.stat().st_size != channels * 9828 * 4:
                raise ValueError("Incorrect native output length")
            raw = np.fromfile(out, dtype=np.float32)
            out.unlink()
            report["images"].append(dict(index=index, image=left.name, inputs=[sha(left), sha(right)],
                                         native_sha256=digest(raw, channels)))
    return report


def verify(root, capture, native, backend, model_sha256, exe_sha256, siamese=False):
    channels = 14 if siamese else 84
    if (native["backend"], native["model_sha256"], native["exe_sha256"], native["channels"]) != (
            backend, model_sha256, exe_sha256, channels):
        raise ValueError("Native capture identity mismatch")
    if len(native["images"]) != 100:
        raise ValueError("Expected 100 native outputs")
    rows = []
    for (index, left, right), row in zip(sample(root), native["images"]):
        inputs = [sha(left), sha(right)]
        if (row["index"], row["image"], row["inputs"]) != (index, left.name, inputs):
            raise ValueError(f"Input mismatch at {left.name}")
        raw, _ = read_capture(capture / (left.stem + ".npz"), inputs, (backend, model_sha256), channels)
        expected = digest(raw, channels)
        if expected != row["native_sha256"]:
            raise ValueError(f"Raw output mismatch at {left.name}")
        rows.append(dict(row, python_sha256=expected))
    return dict(native, images=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    board = commands.add_parser("collect")
    board.add_argument("--model", type=Path, required=True)
    board.add_argument("--executable", type=Path, required=True)
    host = commands.add_parser("verify")
    host.add_argument("--native", type=Path, required=True)
    host.add_argument("--capture", type=Path, required=True)
    host.add_argument("--model-sha256", required=True)
    host.add_argument("--exe-sha256", required=True)
    for command in (board, host):
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--backend", required=True, choices=("x5", "s100", "s100p", "s600"))
        command.add_argument("--siamese", action="store_true")
        command.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    output = args.pop("output")
    if args.pop("mode") == "collect":
        result = collect(**args)
    else:
        args["native"] = json.loads(args["native"].read_bytes())
        result = verify(**args)
    with output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
