# Copyright (c) 2026 D-Robotics Corporation
# SPDX-License-Identifier: Apache-2.0

"""Exercise the native parser, SDK lifecycle and aggregate timing records."""

import subprocess
import sys
import json
import tempfile
from pathlib import Path
import cv2
import numpy as np


def check():
    """Check output on both fake stacks without loading an artifact."""
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        cmd = [
            sys.argv[1],
            "--model-path",
            "fake",
            "--test-img",
            str(Path(__file__).resolve().parents[2] / "test_data/bus.jpg"),
        ]

        def run(*args):
            return subprocess.run(
                [*cmd, *args], cwd=root, check=True, stdout=subprocess.PIPE
            )

        for args in [("-h",), ("--help", "--bad"), ("--bad", "-h", "--bad"), ("--bad", "--help")]:
            help_text = run(*args).stdout
            if b"--runtime-source-sha256" in help_text or b"--executable-sha256" in help_text:
                raise AssertionError("Unexpected digest flags in native help")
            if b"--model-path" not in help_text:
                raise AssertionError("Missing native help")
        run("--no-save")
        report = run(
            "--benchmark",
            "--no-save",
            "--json",
            "ignored",
            "--runs",
            "1",
            "--rounds",
            "1",
            "--warmup",
            "0",
        )
        if json.loads(report.stdout)["timed_frames"] != 1:
            raise AssertionError("Missing stdout timing")
        if list(root.iterdir()):
            raise AssertionError("no-save wrote files")
        run("--output", "out.png")
        labels = cv2.imread(str(root / "out.png"), cv2.IMREAD_UNCHANGED)
        if (
            labels.shape != (640, 640)
            or labels.dtype != np.uint8
            or not np.all(labels == 1)
        ):
            raise AssertionError("wrong IDs")
        for n in (1, 2):
            path = root / f"{n}.json"
            run(
                "--benchmark",
                "--runtime-source-sha256",
                "a" * 64,
                "--executable-sha256",
                "b" * 64,
                "--pipeline-streams",
                str(n),
                "--warmup",
                "0",
                "--runs",
                "1",
                "--rounds",
                "1",
                "--json",
                str(path),
            )
            data = json.loads(path.read_text())
            if (
                data["runtime_source_sha256"] != "a" * 64
                or data["executable_sha256"] != "b" * 64
                or data["timed_frames"] != n
                or data["pipeline_streams"] != n
                or data["resize_type"] != "letterbox"
                or data["implementation"] != "native_cpp_yolo26_semseg"
                or "threshold" in path.read_text()
                or data["throughput_fps"] <= 0
            ):
                raise AssertionError(data)
        for key, value in [
            ("--pipeline-streams", "3"),
            ("--runs", "1x"),
            ("--executable-sha256", "invalid"),
            ("--rounds", "0"),
            ("--warmup", "-1"),
            ("--resize-type", "0"),
        ]:
            if subprocess.call([*cmd, "--benchmark", key, value], cwd=root) != 2:
                raise AssertionError(key)


if __name__ == "__main__":
    check()
